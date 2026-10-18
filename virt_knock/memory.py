"""Peak-memory estimate and warning (port of ``scTenifoldNet::checkMemory``).

The tensor of networks has ``n_genes x n_genes x n_net`` entries, and the
decomposition keeps working copies of it, so memory grows with the square of
the number of genes.  scTenifoldNet 1.4.3 calibrates a simple model on full
pipeline runs::

    required = base + (per_network * n_net + per_gene2) * n_genes^2

with ``base = 2.0e8``, ``per_network = 29.3`` and ``per_gene2 = 43.5`` bytes
(one condition).  This module uses the same model and the same warning message
shape, and reports the largest gene count that fits in the memory currently
available.
"""

import ctypes
import sys
import warnings
from typing import Optional

import numpy as np

__all__ = ["check_memory", "available_memory"]

#: Calibrated model constants from scTenifoldNet 1.4.3 (bytes).
_MEMORY_MODEL = {
    1: {"base": 2.0e8, "per_network": 29.3, "per_gene2": 43.5},
    2: {"base": 3.3e8, "per_network": 37.6, "per_gene2": 82.2},
}


def _available_memory_psutil() -> Optional[tuple]:
    try:
        import psutil  # type: ignore

        memory = psutil.virtual_memory()
        return float(memory.available), float(memory.total)
    except Exception:
        return None


def _memory_windows() -> Optional[tuple]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return float(status.ullAvailPhys), float(status.ullTotalPhys)
    except Exception:
        return None


def _memory_linux() -> Optional[tuple]:
    available = total = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = float(line.split()[1]) * 1024.0
                elif line.startswith("MemTotal:"):
                    total = float(line.split()[1]) * 1024.0
                if available is not None and total is not None:
                    break
    except Exception:
        return None
    if available is None:
        return None
    return available, (total if total is not None else float("nan"))


def available_memory() -> tuple:
    """Return ``(available_bytes, total_bytes)`` for the host, or (nan, nan)."""
    for detector in (_available_memory_psutil,):
        value = detector()
        if value is not None:
            return value
    if sys.platform.startswith("win"):
        value = _memory_windows()
        if value is not None:
            return value
    elif sys.platform.startswith("linux"):
        value = _memory_linux()
        if value is not None:
            return value
    return float("nan"), float("nan")


def check_memory(
    n_genes: int,
    n_nets: int = 10,
    n_conditions: int = 1,
    warn: bool = True,
) -> dict:
    """Estimate peak memory for ``n_genes`` genes and warn if it does not fit.

    Parameters
    ----------
    n_genes : int
        Number of genes in the networks (after QC).
    n_nets : int
        Number of bootstrap networks (default 10).
    n_conditions : {1, 2}
        1 for the virtual-knockout workflow (one tensor), 2 for a two-condition
        network comparison (two tensors).
    warn : bool
        Emit a :class:`UserWarning` when the estimate exceeds the memory
        currently available.

    Returns
    -------
    dict
        ``required`` (estimated peak bytes), ``available``, ``total`` and
        ``max_genes`` (largest gene count that fits; NaN if memory cannot be
        determined).  All values are floats.
    """
    if int(n_conditions) not in _MEMORY_MODEL:
        raise ValueError("'n_conditions' must be 1 or 2")
    n_genes = int(n_genes)
    n_nets = int(n_nets)
    if n_genes < 1:
        raise ValueError("'n_genes' must be positive")
    if n_nets < 1:
        raise ValueError("'n_nets' must be positive")

    model = _MEMORY_MODEL[int(n_conditions)]
    per_gene2 = model["per_network"] * n_nets + model["per_gene2"]
    required = model["base"] + per_gene2 * n_genes ** 2
    available, total = available_memory()
    max_genes = float("nan")
    if np.isfinite(available):
        max_genes = float(np.floor(np.sqrt(max(available - model["base"], 0.0)
                                           / per_gene2)))

    if warn and np.isfinite(available) and required > available:
        gb = lambda value: f"{value / 1e9:.1f}"  # noqa: E731
        warnings.warn(
            f"Estimated peak memory for {n_genes:,} genes and {n_nets} "
            f"network(s) is ~{gb(required)} GB, but only {gb(available)} GB "
            f"of {gb(total)} GB is available. With the memory available, at "
            f"most ~{int(max_genes):,} genes can be used. Consider reducing "
            "the number of genes (e.g. with min_percent / min_exp_avg) or of "
            "networks (n_nets).",
            UserWarning,
            stacklevel=2,
        )
    return {
        "required": float(required),
        "available": float(available),
        "total": float(total),
        "max_genes": max_genes,
    }
