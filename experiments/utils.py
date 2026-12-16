"""Result paths, TensorBoard logging and JSON saving shared by experiment scripts.

Each run writes, under experiments/results/<experiment>/:
    runs/<run_name>/    TensorBoard event file
    <run_name>.json     the experiment record
View with: tensorboard --logdir experiments/results
"""
import atexit
import json
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# PyTorch threads per experiment run. PyTorch's default (one per physical core, 24 here) makes concurrent runs fight
# over the cores, and gains little on networks this small: one per run lets many runs (e.g. parallel sweeps) share them.
# The other libraries' thread pools are limited in experiments/__init__.py.
TORCH_THREADS = 1


def _to_builtin(o):
    """json.dump fallback for numpy scalars and arrays."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


class ExperimentLogger:
    def __init__(self, experiment: str, run_name: str, args=None, tensorboard: bool = True):
        out_dir = RESULTS_DIR / experiment
        self.run_name = run_name
        self.tb_dir = out_dir / "runs" / run_name
        self.json_path = out_dir / f"{run_name}.json"
        self.writer = None

        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter  # only needed when logging to TensorBoard
            self.writer = SummaryWriter(str(self.tb_dir))
            if args is not None:
                rows = "\n".join(f"| {k} | {v} |" for k, v in vars(args).items())
                self.writer.add_text("args", "| arg | value |\n|---|---|\n" + rows)
            atexit.register(self.close)  # flush even if the script crashes

    def scalar(self, tag: str, value, step: int):
        if self.writer is not None:
            self.writer.add_scalar(tag, float(value), step)

    def save_json(self, record: dict) -> Path:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.json_path, "w") as f:
            json.dump(record, f, indent=2, default=_to_builtin)
        return self.json_path

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
