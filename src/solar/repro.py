"""Provenance for runs and analysis outputs: commit, working-tree state, environment."""

import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone

from solar.data import REPO

TAIWAN = timezone(timedelta(hours=8))


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def git_state() -> dict:
    return {
        "commit": _git("rev-parse", "HEAD") or None,
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def provenance() -> dict:
    return {
        **git_state(),
        "time": datetime.now(TAIWAN).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": platform.node(),
        "solar_patch_scale": int(os.environ.get("SOLAR_PATCH_SCALE", "1")),
    }
