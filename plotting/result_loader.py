"""Reading experiment results written by experiments/*.py: JSON records, or TensorBoard logs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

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


def tensorboard_runs(folder: str | Path) -> list[Path]:
    """Every TensorBoard run folder under `folder`, at any depth: each folder holding an events.out.tfevents.* file,
    in path order."""
    runs = sorted({p.parent for p in Path(folder).rglob("events.out.tfevents.*")})
    if not runs:
        raise FileNotFoundError(f"no TensorBoard runs under {folder}")
    return runs


def load_tensorboard(run_dir: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    """One TensorBoard run folder: its scalars, {tag: (steps, values)} in logging order (two values may share a
    step), and the arguments ExperimentLogger logged as a text table, {name: value as a string}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0, "tensors": 0})  # 0: keep every event
    acc.Reload()
    scalars = {}
    for tag in acc.Tags()["scalars"]:
        events = acc.Scalars(tag)
        scalars[tag] = (np.array([e.step for e in events]), np.array([e.value for e in events]))
    args = {}
    for tag in acc.Tags()["tensors"]:
        if tag.startswith("args"):
            table = acc.Tensors(tag)[-1].tensor_proto.string_val[0].decode()
            args.update(re.findall(r"^\| (\S+) \| (.*?) \|$", table, re.MULTILINE))
    args.pop("arg", None)  # the table's header row
    return scalars, args


def finished(scalars: dict) -> bool:
    """Whether a run of experiments.skill_learning_return, given its scalars (load_tensorboard), got to its end: its
    last per_task/return evaluation is the end of its last task, after setup/n_tasks * setup/episodes_per_task
    training episodes."""
    if "per_task/return" not in scalars or "setup/n_tasks" not in scalars:
        return False
    last_episode = scalars["setup/n_tasks"][1][0] * scalars["setup/episodes_per_task"][1][0]
    return scalars["per_task/return"][0][-1] == last_episode
