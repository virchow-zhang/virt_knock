#!/usr/bin/env python3
"""Time the real workflow on synthetic data, with an optional CUDA comparison."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from virt_knock import core


def benchmark(data, device, args):
    previous = core.DEVICE
    core.DEVICE = torch.device(device)
    try:
        times = []
        for i in range(args.repeat + 1):
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                run = core.scTenifoldKnkCUDA(
                    data, ["G0"], pc_solver=args.pc_solver, n_nets=args.nets, n_samp_cells=None, q=.9,
                    qc_kws={"min_lib_size": 0},
                )
                dr = run.run()
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not np.isfinite(dr["Distance"]).all() or not dr["Distance"].max() > 0:
                raise RuntimeError("Benchmark requires a finite, nonzero perturbation")
            if i:
                times.append(elapsed)
            del run, dr
        median = statistics.median(times)
        print(f"{device} PC + CPU alignment and scoring, median {median:.4f} s")
        if device == "cuda":
            print(f"Last-run peak CUDA allocation {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
        return median
    finally:
        core.DEVICE = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genes", type=int, default=300)
    parser.add_argument("--cells", type=int, default=500)
    parser.add_argument("--pc-solver", choices=["svd", "gram"], default="svd",
                        help="PC regression solver (gram is experimental)")
    parser.add_argument("--nets", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    args = parser.parse_args()
    if args.repeat < 1 or args.genes < 4 or args.cells < 4 or args.nets < 1:
        parser.error("Require >=4 genes and cells, >=1 network and repeat")
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        parser.error("CUDA unavailable")
    print(f"PyTorch {torch.__version__}, CPU threads {torch.get_num_threads()}, solver {args.pc_solver}")
    print(f"Synthetic input {args.genes} genes x {args.cells} cells, {args.nets} nets")
    print(f"One warmup, {args.repeat} timed runs, no file I/O or enrichment")
    data = pd.DataFrame(np.random.default_rng(42).poisson(50, (args.genes, args.cells)),
                        index=[f"G{i}" for i in range(args.genes)])
    if args.device in ("cpu", "both"):
        cpu_time = benchmark(data, "cpu", args)
    if args.device in ("cuda", "both") and cuda:
        print(f"GPU {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}")
        gpu_time = benchmark(data, "cuda", args)
        if args.device == "both":
            print(f"Measured CPU / CUDA time ratio {cpu_time/gpu_time:.2f}x")
    elif args.device == "both":
        print("CUDA unavailable. No speedup measurement.")


if __name__ == "__main__":
    main()
