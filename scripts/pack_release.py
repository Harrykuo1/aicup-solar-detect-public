"""Pack the release files that are too large for Git, each part under GitHub's 2 GB limit.

  weights-*.tar    the models of weights/WEIGHTS_MANIFEST.tsv, checked against their SHA-256
  artifacts.tar.gz what scripts/run_infer_v322.sh reads besides the weights: predictions of every
                   model on the test images, panel embeddings and features, the weak labels of the
                   colour hotspot classifier, and the reference predictions of earlier versions

Only weights, coordinates, scores and features go in: a file that looks like an image, or that lies
under the official data folders, stops the program. Unpack every part in the repository root.

Run: python scripts/pack_release.py --root . --out release [--only artifacts|weights]
"""

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PART_LIMIT = 1_900_000_000  # bytes
BUILDS = [
    "configs/v2/build_v2.0.72.json",
    "configs/v2/fusion_eo.json",
    "configs/v2/fusion_ir.json",
    "configs/v3/build_v3.0.0.json",
    "configs/v3/build_v3.2.0.json",
    "configs/v3/build_v3.2.0_plus_geo_delta.json",
    "configs/v3/build_v3.2.1_slot5_geo.json",
]
RANK = "runs/20261020-140000_e0038_rank"
FILES = [
    "artifacts/panels.npz",
    "artifacts/inputs.npz",
    "artifacts/emb_hotrank.npz",
    "artifacts/batches_all.json",
    "artifacts/batches_head.json",
    *(f"{RANK}/full_ref_s{s}/test_scores.npz" for s in range(3)),
    "runs/20261202-001000_v3_models/emb_col_diff.npz",
    "runs/20261024-201219_e0056_vit/emb_large_panel.npz",
    "runs/20261203-232356_v4_a6000_emb/emb_siglip400m_ir_panel.npz",
    "runs/20261204-005700_v4_a6000_emb_b2_siglip2/emb_siglip2_giant_384_ir_panel.npz",
]
VERSIONS = [
    "v1.0.46", "v2.0.65r", "v2.0.69", "v3.0.0", "v3.0.2",
    "v3.0.4", "v3.1.0", "v3.1.1", "v3.1.2_geo", "v3.1.2",
]
IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_paths(node) -> set[str]:
    """Every runs/... path a build config names."""
    if isinstance(node, dict):
        return set().union(*(run_paths(v) for v in node.values())) if node else set()
    if isinstance(node, list):
        return set().union(*(run_paths(v) for v in node)) if node else set()
    return {node} if isinstance(node, str) and node.startswith("runs/") else set()


def weights() -> list[dict]:
    with open(REPO / "weights/WEIGHTS_MANIFEST.tsv", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def artifact_files(root: Path) -> list[str]:
    named = set()
    for c in BUILDS:
        named |= run_paths(json.loads((REPO / c).read_text("utf-8")))
    names = set(FILES) | {f"submissions/{v}/{v}_submission.json" for v in VERSIONS}
    for p in named:
        if p.endswith(".pt"):
            continue
        if (root / p).is_dir():
            names |= {f"{p}/{v}.json" for v in ("orig", "hflip", "vflip", "hvflip")}
        else:
            names.add(p)
    return sorted(names)


def check(root: Path, names: list[str]) -> None:
    missing = [n for n in names if not (root / n).is_file()]
    if missing:
        raise SystemExit("missing:\n  " + "\n  ".join(missing))
    bad = [
        n
        for n in names
        if Path(n).suffix.lower() in IMAGES
        or n.startswith(("data/train_set", "data/test_set", "data/external"))
    ]
    if bad:
        raise SystemExit("not allowed in a release:\n  " + "\n  ".join(bad))


def pack(root: Path, names: list[str], out: Path, mode: str) -> None:
    def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with tarfile.open(out, mode) as tar:
        for n in names:
            tar.add((root / n).resolve(), arcname=n, filter=plain)
    print(f"{out}  {out.stat().st_size / 1e6:.0f} MB  {len(names)} files  {sha256(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO, help="where runs/, artifacts/, ... are")
    ap.add_argument("--out", type=Path, default=REPO / "release")
    ap.add_argument("--only", choices=["artifacts", "weights"], default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.only != "weights":
        names = artifact_files(a.root)
        check(a.root, names)
        pack(a.root, names, a.out / "artifacts.tar.gz", "w:gz")
    if a.only != "artifacts":
        rows = weights()
        check(a.root, [r["relative_path"] for r in rows])
        parts, size = [[]], 0
        for r in rows:
            p = a.root / r["relative_path"]
            if sha256(p) != r["sha256"]:
                raise SystemExit(f"{p}: SHA-256 differs from the manifest")
            if size + p.stat().st_size > PART_LIMIT:
                parts.append([])
                size = 0
            parts[-1].append(r["relative_path"])
            size += p.stat().st_size
        for i, names in enumerate(parts, 1):
            pack(a.root, names, a.out / f"weights-{i}.tar", "w")


if __name__ == "__main__":
    main()
