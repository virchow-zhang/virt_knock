"""Time a single synthetic stress case in a fresh Linux or macOS process."""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from virt_knock import core


def counts(n, cells):
    data = np.random.default_rng(42).poisson(50, (n, cells)).astype("float32")
    # A correlated group reduces the chance of timing a no-op knockout.
    shared = np.random.default_rng(17).integers(-12, 13, size=cells)
    data[:max(4, n // 10)] += shared
    return pd.DataFrame(data, index=[f"G{i:05d}" for i in range(n)])


def run(data, solver, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    core.DEVICE = torch.device(device)
    model = core.scTenifoldKnkCUDA(
        data, ["G00000"], n_nets=1, n_samp_cells=None, pc_solver=solver,
        qc_kws={"remove_outlier_cells": False, "min_lib_size": 0},
    )
    start = time.perf_counter()
    out = model.run()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not (len(out) == len(data) and out["Gene"].is_unique
            and np.isfinite(out.iloc[:, 1:].to_numpy()).all()
            and out["Distance"].max() > 0 and out["adjusted_p-value"].between(0, 1).all()
            and out["p-value"].is_monotonic_increasing):
        raise RuntimeError("Invalid or zero-signal benchmark result")
    rss_unit = 1024**2 if sys.platform == "darwin" else 1024
    print(json.dumps({
        "genes": len(data), "cells": data.shape[1], "device": device, "solver": solver,
        "seconds": round(elapsed, 4),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / rss_unit, 1),
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated()/2**20, 1) if device == "cuda" else None,
        "reserved_gpu_mib": round(torch.cuda.max_memory_reserved()/2**20, 1) if device == "cuda" else None,
        "output_rows": len(out),
    }))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genes", type=int, default=2000)
    parser.add_argument("--cells", type=int, default=500)
    parser.add_argument("--pc-solver", choices=["svd", "gram"], default="svd")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--scores", type=Path, help="Optional output CSV for comparison")
    args = parser.parse_args()
    result = run(counts(args.genes, args.cells), args.pc_solver, args.device)
    if args.scores:
        result.to_csv(args.scores, index=False)
