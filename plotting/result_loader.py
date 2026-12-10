"""Reading experiment results written by experiments/*.py."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def load(experiment: str, file: str | None = None) -> tuple[dict, Path]:
    """One results file from experiments/results/<experiment>: `file` (its
    name in that folder) or, by default, the most recently written one.
    Returns (contents, path).  JSON keys are always strings."""
    folder = RESULTS_DIR / experiment
    if file is not None:
        path = folder / file
    else:
        paths = list(folder.glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"no results in {folder}")
        path = max(paths, key=lambda p: p.stat().st_mtime)
    with open(path) as f:
        return json.load(f), path


def load_all(folder: str | Path) -> list[tuple[dict, Path]]:
    """Every JSON file directly inside `folder` (not its subfolders), as
    (contents, path) pairs in name order."""
    paths = sorted(Path(folder).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no results in {folder}")
    records = []
    for p in paths:
        with open(p) as f:
            records.append((json.load(f), p))
    return records
