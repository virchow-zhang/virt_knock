#!/usr/bin/env python3
"""Benchmark virt_knock end to end on CPU or GPU (designed for a Tesla V100).

The script measures the stages that dominate runtime:

1. matmul core of the PC regression (the headline GPU throughput number)
2. PC network construction, exact scTenifoldNet ``pcNet`` vs randomized SVD
3. CP tensor decomposition (rank-``--td-k``)
4. heat kernel and heat-kernel manifold alignment for all knockouts
5. direction kernel for all knockouts
6. optionally the full pipeline (single knockout, transcriptome-wide) at the
   smallest gene size

Everything runs on synthetic scRNA-seq-like counts unless ``--matrix`` is
given.  Results are written to JSON and a Markdown table.

Typical V100 run::

    python benchmark/bench_v100.py --device cuda \\
        --genes 1000 3000 5000 --cells 20000 --n-nets 10 \\
        --output benchmark/results_v100

CPU reference run::

    python benchmark/bench_v100.py --device cpu --genes 1000 --cells 5000 \\
        --n-nets 3 --n-samp-cells 500 --output benchmark/results_cpu
"""

import argparse
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

# Must be set before numpy/torch load their OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# The library resolves its device at import time. Hide CUDA on a CPU
# benchmark even for third-party routines that choose their own device.
if __name__ == "__main__":
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    requested = early.parse_known_args()[0].device
    if requested == "cpu" or (requested == "auto" and os.getenv("VIRT_KNOCK_DEVICE", "").strip().lower() == "cpu"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if requested != "auto":
        os.environ["VIRT_KNOCK_DEVICE"] = requested

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from virt_knock import (  # noqa: E402
    build_pc_networks,
    cpm_normalize,
    heat_kernel,
    hk_manifold_alignment,
    knockout_direction,
    run_qc,
    strict_direction,
    tensor_decompose_cp,
)
from virt_knock.core import scTenifoldKnkCUDA  # noqa: E402


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_gb(device):
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1e9


def _reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def timed(device, fn):
    """Run ``fn`` and return (result, seconds, peak GPU GB)."""
    _reset_peak(device)
    gc.collect()
    _sync(device)
    t0 = time.perf_counter()
    result = fn()
    _sync(device)
    elapsed = time.perf_counter() - t0
    return result, elapsed, _peak_gb(device)


def _fmt(seconds):
    if seconds < 1:
        return f"{seconds*1000:.0f} ms"
    if seconds < 90:
        return f"{seconds:.1f} s"
    return f"{seconds/60:.1f} min"


def synthetic_counts(n_genes, n_cells, seed=1, n_modules=5):
    """Poisson counts from a handful of co-expression modules."""
    rng = np.random.default_rng(seed)
    modules = rng.gamma(shape=2.0, scale=1.0, size=(n_modules, n_cells))
    loadings = np.zeros((n_genes, n_modules), dtype=np.float32)
    idx = np.arange(n_genes)
    loadings[idx, idx % n_modules] = rng.uniform(0.5, 2.0, n_genes)
    lam = 5.0 * (loadings @ modules.astype(np.float32))
    counts = rng.poisson(np.clip(lam, 0, None))
    genes = [f"g{i}" for i in range(n_genes)]
    cells = [f"c{i}" for i in range(n_cells)]
    return pd.DataFrame(counts.astype(np.int32), index=genes, columns=cells)


def bench_matmul(device):
    """Dense matmul core used by the PC regression (832 x 42507 @ 42507 x 7901)."""
    if device.type != "cuda":
        return None
    m, k, n = 832, 42507, 7901
    a = torch.randn(m, k, device=device, dtype=torch.float32)
    b = torch.randn(k, n, device=device, dtype=torch.float32)
    for _ in range(2):
        _ = a @ b
    _sync(device)
    runs = 5
    t0 = time.perf_counter()
    for _ in range(runs):
        c = a @ b
    _sync(device)
    elapsed = (time.perf_counter() - t0) / runs
    tflops = 2 * m * k * n / elapsed / 1e12
    del a, b, c
    torch.cuda.empty_cache()
    return {"seconds": elapsed, "tflops": tflops,
            "shape": [m, k, n], "dtype": "float32"}


def _wt_from_networks(networks, gene_names, td_k, td_max_iter, seed):
    """CP denoise, then strict-direction/transpose as in the pipeline."""
    wt = tensor_decompose_cp(
        networks, gene_names=gene_names, k=td_k,
        max_iter=td_max_iter, random_state=seed,
    )
    wt_arr = strict_direction(wt.values, 0.0).T.copy()
    np.fill_diagonal(wt_arr, 0)
    fit = float(wt.attrs.get("cp_fit", float("nan")))
    return pd.DataFrame(wt_arr, index=wt.index, columns=wt.columns), fit


def bench_size(args, device, n_genes, data=None):
    result = {"n_genes": n_genes, "n_cells": args.cells if data is None else data.shape[1]}

    if data is None:
        print(f"\n=== {n_genes} genes x {args.cells} cells ===")
        t0 = time.perf_counter()
        data = synthetic_counts(n_genes, args.cells, seed=args.seed)
        result["synthetic_s"] = time.perf_counter() - t0
    else:
        print(f"\n=== input matrix: {data.shape[0]} genes x {data.shape[1]} cells ===")
        n_genes = data.shape[0]
        result["n_genes"] = n_genes
        result["n_cells"] = data.shape[1]

    # QC + CPM
    print("[1/7] QC + CPM ...")
    qc_kws = dict(min_lib_size=args.min_lib_size, remove_outlier_cells=True,
                  max_mt_ratio=None, min_percent=args.min_percent,
                  min_exp_avg=0.0, min_exp_sum=0.0)
    qc_data, t_qc, mem = timed(device, lambda: run_qc(data, **qc_kws))
    cpm_data, t_cpm, _ = timed(device, lambda: cpm_normalize(qc_data))
    result["qc_s"] = t_qc
    result["cpm_s"] = t_cpm
    result["n_genes_qc"] = qc_data.shape[0]
    result["n_cells_qc"] = qc_data.shape[1]
    print(f"    QC {_fmt(t_qc)}, CPM {_fmt(t_cpm)} -> "
          f"{qc_data.shape[0]} genes x {qc_data.shape[1]} cells")

    # Optional feature selection for large real matrices: keep the top-|V|
    # genes after QC.  The heat/direction kernels still use the full QC matrix
    # (their log-CPM library sizes must be computed over all genes), while the
    # PC networks / CP tensor are built on the selected genes.
    net_data = cpm_data
    if args.top_genes and args.top_genes < cpm_data.shape[0]:
        variances = cpm_data.var(axis=1)
        top = variances.nlargest(int(args.top_genes)).index
        net_data = cpm_data.loc[top]
        result["top_genes"] = int(args.top_genes)
        result["n_genes_input"] = cpm_data.shape[0]
        print(f"    feature selection: {cpm_data.shape[0]} -> "
              f"{net_data.shape[0]} most variable genes")
    result["n_genes"] = net_data.shape[0]

    gene_names = net_data.index.to_numpy()
    networks = None
    wt = None

    # PC networks, exact
    print("[2/7] PC networks (exact scTenifoldNet pcNet) ...")
    exact_nets, t_exact, mem_exact = timed(device, lambda: build_pc_networks(
        net_data, n_nets=args.n_nets, n_samp_cells=args.n_samp_cells,
        n_comp=args.n_comp, q=args.q, random_state=args.seed, method="exact",
        verbose=False,
    ))
    result["pc_exact_total_s"] = t_exact
    result["pc_exact_per_net_s"] = t_exact / args.n_nets
    result["pc_exact_peak_gb"] = mem_exact
    print(f"    {args.n_nets} nets in {_fmt(t_exact)} "
          f"({t_exact/args.n_nets:.2f} s/net, peak {mem_exact:.2f} GB)")

    # PC networks, randomized (approximation of 0.4)
    t_rnd = float("nan")
    if not args.skip_randomized:
        print("[3/7] PC networks (randomized SVD) ...")
        rnd_nets, t_rnd, mem_rnd = timed(device, lambda: build_pc_networks(
            net_data, n_nets=args.n_nets, n_samp_cells=args.n_samp_cells,
            n_comp=args.n_comp, q=args.q, random_state=args.seed,
            method="randomized", verbose=False,
        ))
        result["pc_randomized_total_s"] = t_rnd
        result["pc_randomized_per_net_s"] = t_rnd / args.n_nets
        result["pc_randomized_peak_gb"] = mem_rnd
        mean_rnd = np.mean(rnd_nets, axis=0)
        del rnd_nets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"    {args.n_nets} nets in {_fmt(t_rnd)} "
              f"({t_rnd/args.n_nets:.2f} s/net)")

    # CP tensor decomposition
    print("[4/7] CP tensor decomposition ...")
    (wt, fit), t_cp, mem_cp = timed(
        device, lambda: _wt_from_networks(
            exact_nets, gene_names, args.td_k, args.td_max_iter, args.seed))
    result["cp_s"] = t_cp
    result["cp_fit"] = fit
    result["cp_peak_gb"] = mem_cp
    result["td_k"] = args.td_k
    print(f"    CP k={args.td_k} in {_fmt(t_cp)} (fit {fit:.6f}, "
          f"peak {mem_cp:.2f} GB)")

    if not args.skip_randomized and "pc_randomized_total_s" in result:
        mean_exact = np.mean(exact_nets, axis=0)
        # correlation of the WT networks (ignoring scale)
        a = mean_exact.ravel().astype(np.float64)
        b = mean_rnd.ravel().astype(np.float64)
        result["pc_network_correlation"] = float(np.corrcoef(a, b)[0, 1])
        print(f"    exact vs randomized mean-network correlation: "
              f"{result['pc_network_correlation']:.5f}")
        del mean_exact, a, b
    del exact_nets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Heat kernel
    print("[5/7] Heat kernel ...")
    H, t_heat, mem_heat = timed(
        device, lambda: heat_kernel(wt, t=args.heat_t,
                                    return_tensor=device.type == "cuda"))
    result["heat_kernel_s"] = t_heat
    result["heat_kernel_peak_gb"] = mem_heat
    print(f"    {wt.shape[0]}x{wt.shape[1]} heat kernel in {_fmt(t_heat)} "
          f"(peak {mem_heat:.2f} GB)")

    # Heat-kernel manifold alignment for all knockouts
    all_genes = list(wt.index)
    print(f"[6/7] Heat manifold alignment for {len(all_genes)} knockouts ...")
    distances, t_hk, mem_hk = timed(device, lambda: hk_manifold_alignment(
        wt, qc_data, gKO=[[g] for g in all_genes], t=args.heat_t, H=H))
    result["hk_all_knockouts_s"] = t_hk
    result["hk_all_knockouts_peak_gb"] = mem_hk
    result["hk_distances_shape"] = list(distances.shape)
    print(f"    {distances.shape[0]} knockouts x {distances.shape[1]} genes "
          f"in {_fmt(t_hk)} (peak {mem_hk:.2f} GB)")
    del distances
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Direction kernel for all knockouts
    print("[7/7] Direction kernel for all knockouts ...")
    _, t_dir, mem_dir = timed(device, lambda: knockout_direction(
        qc_data, gKO=[[g] for g in all_genes], genes=all_genes,
        t=args.direction_t))
    result["direction_all_knockouts_s"] = t_dir
    result["direction_all_knockouts_peak_gb"] = mem_dir
    print(f"    direction in {_fmt(t_dir)} (peak {mem_dir:.2f} GB)")
    del H
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Optional full pipeline at this size
    if args.e2e and n_genes <= args.e2e_max_genes:
        print("[e2e] full pipeline (single + transcriptome-wide) ...")
        qc_kws_full = dict(min_lib_size=args.min_lib_size,
                           remove_outlier_cells=True, max_mt_ratio=None,
                           min_percent=args.min_percent,
                           min_exp_avg=0.0, min_exp_sum=0.0)
        result["start_e2e"] = time.time()
        for method in ("heat", "manifold"):
            sc = scTenifoldKnkCUDA(
                data, ko_genes=[all_genes[0]], n_nets=args.n_nets,
                n_samp_cells=args.n_samp_cells, n_comp=args.n_comp,
                q=args.q, ma_method=method, cpm=True,
                pc_method="exact", td_method="cp", td_k=args.td_k,
                td_max_iter=args.td_max_iter, random_state=args.seed,
                qc_kws=qc_kws_full,
            )
            _, elapsed, peak = timed(device, sc.run)
            result[f"e2e_single_{method}_s"] = elapsed
            result[f"peak_single_{method}_gb"] = peak
            print(f"    single knockout, {method}: "
                  f"{_fmt(result[f'e2e_single_{method}_s'])}")

        sc = scTenifoldKnkCUDA(
            data, None, n_nets=args.n_nets, n_samp_cells=args.n_samp_cells,
            n_comp=args.n_comp, q=args.q, transcriptome_wide=True,
            ma_method="heat", cpm=True, pc_method="exact", td_method="cp",
            td_k=args.td_k, td_max_iter=args.td_max_iter,
            random_state=args.seed, qc_kws=qc_kws_full,
        )
        tw, elapsed, peak = timed(device, lambda: sc.run_transcriptome_wide(
            target_genes=all_genes[:min(100, len(all_genes))]))
        result["e2e_tw100_s"] = elapsed
        result["peak_tw100_gb"] = peak
        print(f"    transcriptome-wide, 100 knockouts: "
              f"{_fmt(result['e2e_tw100_s'])}")
        result["end_e2e"] = time.time()
        del tw

    del qc_data, cpm_data, data, wt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA requested but not available: "
            + (torch.cuda.get_device_name(0) if False else
               "check the NVIDIA driver / torch build")
        )
    return torch.device(name)


def device_info(device):
    info = {
        "device": str(device),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        info.update({
            "gpu": prop.name,
            "gpu_memory_gb": prop.total_memory / 1e9,
            "gpu_capability": list(torch.cuda.get_device_capability(device)),
            "cuda_version": torch.version.cuda,
        })
    return info


def markdown_report(results, info, args):
    lines = [
        "# virt_knock benchmark",
        "",
        f"- device: `{info['device']}`"
        + (f" ({info.get('gpu')})" if info.get("gpu") else ""),
        f"- torch: {info['torch']}, CUDA: {info.get('cuda_version', 'n/a')}",
        f"- platform: {info['platform']}",
        f"- generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- networks: {args.n_nets} x {args.n_samp_cells or 'all'} cells, "
        f"n_comp={args.n_comp}, q={args.q}, td_k={args.td_k}",
        "",
    ]
    if results.get("matmul"):
        mm = results["matmul"]
        lines += [
            "## Dense matmul core",
            "",
            f"{mm['shape'][0]} x {mm['shape'][1]} @ {mm['shape'][1]} x "
            f"{mm['shape'][2]} ({mm['dtype']}): **{mm['tflops']:.1f} TFLOPS**, "
            f"{mm['seconds']*1000:.1f} ms/op",
            "",
        ]
    lines += [
        "## Stages",
        "",
        "| genes | cells | PC exact | PC randomized | CP | heat kernel | "
        "hk all KOs | direction |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in results["sizes"]:
        def cell(key, per_net=False):
            if key not in r or r[key] != r[key]:
                return "—"
            value = r[key]
            if per_net:
                return f"{value:.2f} s/net"
            return _fmt(value)
        lines.append(
            f"| {r['n_genes']} | {r['n_cells']} | "
            f"{cell('pc_exact_total_s')} | {cell('pc_randomized_total_s')} | "
            f"{cell('cp_s')} | {cell('heat_kernel_s')} | "
            f"{cell('hk_all_knockouts_s')} | "
            f"{cell('direction_all_knockouts_s')} |"
        )
    lines += ["", "## End-to-end", ""]
    for r in results["sizes"]:
        e2e = {k: v for k, v in r.items() if k.startswith("e2e_")}
        if e2e:
            lines.append(f"- {r['n_genes']} genes: " + ", ".join(
                f"{k[4:]} {_fmt(v)}" for k, v in e2e.items()))
    lines += [
        "",
        "`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all "
        f"{args.n_nets} networks; `CP` = rank-{args.td_k} CP decomposition; "
        "`hk all KOs` = heat-kernel manifold alignment for every gene as a "
        "knockout; `direction` = direction kernel for every gene. "
        "Peak GPU memory per stage is in the JSON output.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--genes", nargs="+", type=int,
                        default=[1000, 3000, 5000])
    parser.add_argument("--cells", type=int, default=20000)
    parser.add_argument("--n-nets", type=int, default=10)
    parser.add_argument("--n-samp-cells", type=int, default=500)
    parser.add_argument("--n-comp", type=int, default=3)
    parser.add_argument("--q", type=float, default=0.9)
    parser.add_argument("--td-k", type=int, default=3)
    parser.add_argument("--td-max-iter", type=int, default=1000)
    parser.add_argument("--heat-t", type=float, default=10.0)
    parser.add_argument("--direction-t", type=float, default=5.0)
    parser.add_argument("--min-lib-size", type=float, default=1000)
    parser.add_argument("--min-percent", type=float, default=0.05)
    parser.add_argument("--top-genes", type=int, default=0,
                        help="for real matrices: keep only the N most variable "
                             "genes after QC (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--matrix", default=None,
                        help="optional real matrix (CSV/TSV, genes x cells) "
                             "instead of synthetic data")
    parser.add_argument("--sep", default=",")
    parser.add_argument("--transpose", action="store_true",
                        help="input matrix is cells x genes")
    parser.add_argument("--skip-randomized", action="store_true",
                        help="skip the randomized-SVD PC network benchmark")
    parser.add_argument("--e2e", action="store_true", default=True,
                        help="run the full pipeline at the smallest size")
    parser.add_argument("--no-e2e", dest="e2e", action="store_false")
    parser.add_argument("--e2e-max-genes", type=int, default=1500)
    parser.add_argument("--output", default="benchmark/results")
    args = parser.parse_args()

    from virt_knock import core, heat, pcnet, tensor
    device = core.DEVICE if args.device == "auto" else resolve_device(args.device)
    if any(mod.DEVICE != device for mod in (core, heat, pcnet, tensor)):
        raise RuntimeError("Benchmark device does not match library device")
    if device.type == "cpu" and torch.cuda.is_available():
        raise RuntimeError("CPU benchmark requires CUDA isolation")
    info = device_info(device)
    print("=" * 72)
    print("  virt_knock benchmark")
    print("=" * 72)
    for key, value in info.items():
        print(f"  {key}: {value}")
    print("=" * 72)

    results = {"info": info, "config": vars(args), "sizes": []}
    results["matmul"] = bench_matmul(device)
    if results["matmul"]:
        mm = results["matmul"]
        print(f"Matmul core: {mm['tflops']:.1f} TFLOPS "
              f"({mm['seconds']*1000:.1f} ms/op)")

    data = None
    if args.matrix:
        data = pd.read_csv(args.matrix, sep=args.sep, index_col=0)
        if args.transpose:
            data = data.T
        sizes = [data.shape[0]]
    else:
        sizes = args.genes

    for n_genes in sizes:
        try:
            results["sizes"].append(
                bench_size(args, device, n_genes, data if args.matrix else None))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"  SKIPPED {n_genes} genes: CUDA out of memory")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                results["sizes"].append({"n_genes": n_genes,
                                         "skipped": "CUDA out of memory"})
            else:
                raise

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.with_suffix(".json")
    md_path = out.with_suffix(".md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)
    report = markdown_report(results, info, args)
    md_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved: {json_path}\nSaved: {md_path}")


if __name__ == "__main__":
    main()
