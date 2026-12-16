"""Experiment scripts, each run from the repository root as python -m experiments.<name>.

Every run uses one core by default, so that many runs (parallel sweeps, say) can share the machine. The thread pools
of the numerical libraries (OpenMP, MKL, OpenBLAS: numpy's starts one thread per core) are limited here, before numpy
or torch is imported; the experiments also set PyTorch's threads to utils.TORCH_THREADS. A value already set in the
environment is kept.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
