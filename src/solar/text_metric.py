"""Scorers for root-cause text: callables mapping (candidates, references) to scores.

`kit_bertscore` is the evaluation kit's setting (section 7.3: bert-base-chinese, layer 8, no
idf, rescaled with the package's Chinese baseline, so scores can be negative). The BERTScore
scorer keeps the other settings as options for older analyses. The other
scorers need no model, score in [0, 1] and are for tests and quick local proxies.
"""

from collections import Counter
from collections.abc import Sequence


def exact_scorer(cands: Sequence[str], refs: Sequence[str]) -> list[float]:
    return [float(c.strip() == r.strip()) for c, r in zip(cands, refs, strict=True)]


def char_f1_scorer(cands: Sequence[str], refs: Sequence[str]) -> list[float]:
    """Character-bag F1: a model-free proxy of BERTScore for Chinese text."""
    out = []
    for c, r in zip(cands, refs, strict=True):
        cc, rc = Counter(c.strip()), Counter(r.strip())
        overlap = sum((cc & rc).values())
        if overlap == 0:
            out.append(0.0)
            continue
        p, q = overlap / sum(cc.values()), overlap / sum(rc.values())
        out.append(2 * p * q / (p + q))
    return out


class BertScoreScorer:
    """BERTScore F1 through the `bert-score` package (imported lazily; not a core dependency)."""

    def __init__(
        self,
        model_type: str = "bert-base-chinese",
        num_layers: int | None = None,
        rescale_with_baseline: bool = False,
        idf: bool = False,
        device: str | None = None,
        batch_size: int = 64,
    ):
        from bert_score import BERTScorer

        kwargs = {"model_type": model_type, "lang": "zh", "idf": idf, "batch_size": batch_size}
        if num_layers is not None:
            kwargs["num_layers"] = num_layers
        if device is not None:
            kwargs["device"] = device
        self._scorer = BERTScorer(rescale_with_baseline=rescale_with_baseline, **kwargs)
        self._cache: dict[tuple[str, str], float] = {}

    def __call__(self, cands: Sequence[str], refs: Sequence[str]) -> list[float]:
        todo = sorted({(c, r) for c, r in zip(cands, refs, strict=True)} - self._cache.keys())
        if todo:
            _, _, f1 = self._scorer.score([c for c, _ in todo], [r for _, r in todo])
            self._cache.update(zip(todo, (float(x) for x in f1), strict=True))
        return [self._cache[(c, r)] for c, r in zip(cands, refs, strict=True)]


def kit_bertscore(**kwargs) -> BertScoreScorer:
    """BERTScore F1 as the evaluation kit computes it (section 7.3)."""
    return BertScoreScorer(
        model_type="bert-base-chinese",
        num_layers=8,
        rescale_with_baseline=True,
        idf=False,
        **kwargs,
    )
