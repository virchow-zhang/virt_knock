#!/usr/bin/env python3
"""Batch TF virtual knockout pipeline (scTenifoldKnk 2.0 workflow).

Runs QC (+ CPM normalization) once, builds a shared PC network ensemble and WT
tensor (cached), then:

* ``--ma-method heat`` (default): reads the perturbation distances of **all**
  TFs from one heat kernel of the WT network (scTenifoldKnk 2.0
  ``hkManifoldAlignment``);
* ``--ma-method manifold``: runs one manifold alignment per TF (the original
  route, exact but much slower for large TF lists).

Per TF it computes the differential regulation table (Box-Cox Z / chi-square /
FDR / predicted direction) and, optionally, GSEA + ORA enrichment.

Resume-friendly: skips TFs whose ``d_regulation.csv`` already exists.

Examples:
  # Heat-kernel TF screen with enrichment
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out --tf-list tf_list.txt

  # Manifold alignment per TF (slower)
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out -l tfs.txt \
      --ma-method manifold

  # GPU-only mode (skip enrichment)
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out -l tfs.txt --no-enrich

  # Auto-discover TFs from Enrichr libraries
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out \
      --tf-source TRRUST_Transcription_Factors_2019
"""

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from virt_knock import (  # noqa: E402
    build_pc_networks,
    cpm_normalize,
    differential_regulation_from_distances,
    run_enrichment_all,
    run_qc,
    scTenifoldKnkCUDA,
    strict_direction,
    tensor_decompose_cp,
    tensor_decompose_mean,
)
from virt_knock._device import DEVICE  # noqa: E402


def _safe_token(text: str) -> str:
    cleaned = re.sub(r'[\\/:\x00]+', '_', str(text).strip())
    return cleaned.strip(" .") or "gene"


def _wt_cache_fingerprint(qc_data: pd.DataFrame, args, prior_network=None) -> str:
    """Deterministic fingerprint of every input/parameter that determines the WT network."""
    prior_edges = []
    if prior_network is not None:
        prior_edges = [
            (str(r), str(t))
            for r, t in zip(prior_network.iloc[:, 0], prior_network.iloc[:, 1])
        ]
    payload = {
        "matrix_abspath": os.path.abspath(args.matrix),
        "genes": [str(g) for g in qc_data.index],
        "cells": [str(c) for c in qc_data.columns],
        "cpm": bool(args.cpm),
        "pc_method": args.pc_method,
        "td_method": args.td_method,
        "td_k": int(args.td_k),
        "td_max_iter": int(args.td_max_iter),
        "n_nets": int(args.n_nets),
        "n_samp_cells": args.n_samp_cells,
        "n_comp": int(args.n_comp),
        "q_thresh": float(args.q_thresh),
        "strict_lambda": float(args.strict_lambda),
        "seed": int(args.seed),
        "rng_mode": args.rng_mode,
        "prior_edges": prior_edges,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:12]


def parse_args():
    p = argparse.ArgumentParser(
        description="Batch TF virtual knockout pipeline (scTenifoldKnk 2.0)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("-m", "--matrix", required=True,
                   help="Path to expression matrix CSV/CSV.GZ (genes x cells)")
    p.add_argument("-o", "--output", required=True,
                   help="Output directory")
    p.add_argument("-l", "--tf-list",
                   help="Path to TF list file (one gene symbol per line). "
                        "If omitted, TFs are discovered via --tf-source.")
    p.add_argument("--tf-source", nargs="+",
                   default=["TRRUST_Transcription_Factors_2019",
                            "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
                            "ENCODE_TF_ChIP-seq_2015"],
                   help="Enrichr library names for TF discovery")
    p.add_argument("--no-enrich", dest="enrich", action="store_false", default=True,
                   help="Skip enrichment analysis")
    p.add_argument("--gsea-libs", nargs="+",
                   default=["GO_Biological_Process_2023", "KEGG_2021_Human",
                            "Reactome_2022"],
                   help="GSEA library names")
    p.add_argument("--ora-libs", nargs="+",
                   default=["GO_Biological_Process_2023", "KEGG_2021_Human",
                            "Reactome_2022"],
                   help="ORA library names")
    p.add_argument("--ma-method", choices=["heat", "manifold"], default="heat",
                   help="WT/KO comparison: one heat kernel for all TF knockouts "
                        "(default) or one manifold alignment per TF")
    p.add_argument("--heat-t", type=float, default=10.0,
                   help="Heat-kernel diffusion time (default: 10)")
    p.add_argument("--direction", dest="direction", action="store_true",
                   default=True, help="Predict response directions (default: on)")
    p.add_argument("--no-direction", dest="direction", action="store_false",
                   help="Do not predict response directions")
    p.add_argument("--direction-t", type=float, default=5.0,
                   help="Direction-kernel diffusion time (default: 5)")
    p.add_argument("--regress-lib-size", action="store_true",
                   help="Regress log library size out before the direction kernel")
    p.add_argument("--empirical-null", action="store_true",
                   help="Use the locfdr empirical null for differential regulation p-values")
    p.add_argument("--no-cpm", dest="cpm", action="store_false", default=True,
                   help="Skip CPM normalization (input already normalized)")
    p.add_argument("-n", "--n-nets", type=int, default=10,
                   help="Number of bootstrap PC networks (default: 10)")
    p.add_argument("-s", "--n-samp-cells", type=int, default=None,
                   help="Cells per subsample; omit for all cells (default)")
    p.add_argument("--n-comp", type=int, default=3,
                   help="PC components per gene regression (default: 3)")
    p.add_argument("--q-thresh", type=float, default=0.9,
                   help="Quantile threshold for edge pruning (default: 0.9)")
    p.add_argument("--strict-lambda", type=float, default=0.0,
                   help="Direction pruning strength (default: 0)")
    p.add_argument("--pc-method", choices=["exact", "randomized"],
                   default="exact",
                   help="PC network solver: exact scTenifoldNet pcNet "
                        "(default) or randomized approximation")
    p.add_argument("--td-method", choices=["cp", "mean"], default="cp",
                   help="Tensor decomposition: CP (default, as scTenifoldKnk) "
                        "or bootstrap mean")
    p.add_argument("--td-k", type=int, default=3, help="CP rank (default: 3)")
    p.add_argument("--td-max-iter", type=int, default=1000,
                   help="CP-ALS maximum iterations (default: 1000)")
    p.add_argument("--ma-dim", type=int, default=2,
                   help="Manifold alignment dimension (manifold route only)")
    p.add_argument("--min-lib-size", type=float, default=1000,
                   help="Min library size per cell (default: 1000)")
    p.add_argument("--max-mt-ratio", type=float, default=0.1,
                   help="Max mitochondrial read fraction per cell "
                        "(default: 0.1; -1 disables)")
    p.add_argument("--prior-network", default=None,
                   help="Two-column file (regulators, targets) whose edges keep "
                        "their weight through the q filter")
    p.add_argument("--no-memory-check", dest="check_mem", action="store_false",
                   default=True, help="Skip the peak-memory estimate/warning")
    p.add_argument("--min-percent", type=float, default=0.01,
                   help="Min fraction of cells expressing a gene (default: 0.01)")
    p.add_argument("--min-exp-avg", type=float, default=0.01,
                   help="Min mean expression (default: 0.01)")
    p.add_argument("--rng-mode", choices=["r","numpy"], default="r")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sep", default=None,
                   help="Input field separator (default: ','; tab for .tsv/.txt files)")
    p.add_argument("--transpose", choices=["never", "auto", "always"], default="never",
                   help="Input orientation: 'never' (default; genes x cells), "
                        "'always' (cells x genes), or 'auto' (transpose when there "
                        "are more columns than rows)")
    p.add_argument("--no-resume", action="store_true",
                   help="Force re-run all TFs (ignore cached results)")
    p.add_argument("--force-wt", action="store_true",
                   help="Force rebuild of the WT network (ignore cache)")
    return p.parse_args()


def discover_tfs_from_enrichr(library_names, qc_genes):
    """Download TF gene sets from Enrichr and cross-reference with QC genes."""
    import gseapy

    tf_set = set()
    for lib_name in library_names:
        try:
            lib = gseapy.parser.get_library(name=lib_name)
            for key in lib:
                tf_set.add(key.split(" ")[0].upper())
            print(f"    {lib_name}: {len(lib)} entries -> {len(tf_set)} unique TFs")
        except Exception as exc:
            print(f"    {lib_name} download failed: {exc}")

    qc_upper = {str(g).upper(): g for g in qc_genes}
    return sorted(qc_upper[tf] for tf in sorted(tf_set) if tf in qc_upper)


def load_tfs_from_file(tf_path, qc_genes):
    with open(tf_path) as handle:
        all_tfs = sorted({line.strip() for line in handle if line.strip()})
    qc_lower = {str(g).lower(): g for g in qc_genes}
    return [qc_lower[tf.lower()] for tf in all_tfs if tf.lower() in qc_lower]


def build_wt_network(counts, args, prior_network=None):
    """Build the WT network: PC networks -> CP/mean -> direction -> transpose."""
    import torch

    print(f"\n[4] Building {args.n_nets} PC networks ({args.pc_method}) ...")
    t0 = time.perf_counter()
    packed = (
        DEVICE.type == "cuda"
        and args.td_method == "cp"
        and args.pc_method == "exact"
        and counts.shape[0] >= 8192
        and args.q_thresh >= 0.8
    )
    networks = build_pc_networks(
        counts,
        n_nets=args.n_nets,
        n_samp_cells=args.n_samp_cells,
        n_comp=args.n_comp,
        q=args.q_thresh,
        random_state=args.seed, rng_mode=args.rng_mode,
        method=args.pc_method,
        prior_network=prior_network,
        _packed=packed,
    )
    print(f"    Built {len(networks)} networks in {time.perf_counter()-t0:.1f}s")

    print(f"\n[5] Building WT tensor ({args.td_method}) ...")
    t0 = time.perf_counter()
    if args.td_method == "cp":
        if packed and torch.cuda.is_available():
            torch.cuda.empty_cache()
        wt = tensor_decompose_cp(
            networks,
            gene_names=counts.index.to_numpy(),
            k=args.td_k,
            max_iter=args.td_max_iter,
            random_state=args.seed, rng_mode=args.rng_mode,
        )
    else:
        wt = tensor_decompose_mean(networks, counts.index.to_numpy())
    del networks
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wt_arr = strict_direction(wt.values, args.strict_lambda).T.copy()
    np.fill_diagonal(wt_arr, 0)
    wt = pd.DataFrame(wt_arr, index=wt.index, columns=wt.columns)
    print(f"    WT network: {wt.shape}, non-zero edges: {(wt.values != 0).sum():,}")
    print(f"    Wall time: {time.perf_counter()-t0:.1f}s")
    return wt


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    print("=" * 70)
    print("  Batch TF Virtual Knockout Pipeline (scTenifoldKnk 2.0 workflow)")
    print("=" * 70)
    print(f"  Started:     {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Matrix:      {args.matrix}")
    print(f"  Output:      {args.output}")
    print(f"  N nets:      {args.n_nets}")
    print(f"  Network:     {args.pc_method} PC / {args.td_method} tensor")
    print(f"  Alignment:   {args.ma_method}")
    print(f"  Direction:   {'ON' if args.direction else 'OFF'}")
    print(f"  CPM:         {'ON' if args.cpm else 'OFF'}")
    print(f"  Enrichment:  {'ON' if args.enrich else 'OFF'}")

    prior_network = None
    if args.prior_network:
        from virt_knock.prior import read_prior_network

        prior_sep = args.sep or (
            "\t" if args.matrix.lower().endswith((".tsv", ".txt")) else ","
        )
        prior_network = read_prior_network(args.prior_network, sep=prior_sep)
        print(f"  Prior edges: {len(prior_network)}")

    # ── 1. Load ──────────────────────────────────────────────────────────
    print("\n[1] Loading expression matrix ...")
    sep = args.sep
    if sep is None:
        sep = "\t" if args.matrix.lower().endswith((".tsv", ".txt")) else ","
    data = pd.read_csv(args.matrix, sep=sep, index_col=0)
    if args.transpose == "always" or (
            args.transpose == "auto" and data.shape[1] > data.shape[0]):
        data = data.T
    if data.index.has_duplicates:
        raise ValueError("Input expression matrix contains duplicate gene names")
    print(f"    Loaded: {data.shape[0]:,} genes x {data.shape[1]:,} cells")

    # ── 2. QC + CPM ──────────────────────────────────────────────────────
    print("\n[2] Running QC ...")
    qc_kws = {
        "min_lib_size": args.min_lib_size,
        "remove_outlier_cells": True,
        "max_mt_ratio": (None if args.max_mt_ratio < 0
                         else args.max_mt_ratio),
        "min_percent": args.min_percent,
        "min_exp_avg": args.min_exp_avg,
    }
    qc_data = run_qc(data, **qc_kws)
    print(f"    QC result: {qc_data.shape[0]:,} genes x {qc_data.shape[1]:,} cells")
    del data
    if qc_data.shape[1] == 0 or qc_data.shape[0] <= args.n_comp:
        print("ERROR: Insufficient cells or genes remained after QC. Exiting.")
        sys.exit(1)

    qc_matrix_path = os.path.join(args.output, "qc_expression_matrix.csv.gz")
    qc_data.to_csv(qc_matrix_path, compression="gzip")
    print(f"    Saved QC matrix: {qc_matrix_path}")

    print("\n[3] CPM normalization ...")
    counts = cpm_normalize(qc_data) if args.cpm else qc_data.copy()
    print(f"    Normalized matrix: {counts.shape[0]:,} genes x {counts.shape[1]:,} cells")

    # ── 3. Identify TFs ──────────────────────────────────────────────────
    print("\n[3b] Identifying transcription factors ...")
    if args.tf_list:
        print(f"    Loading TFs from: {args.tf_list}")
        qc_tfs = load_tfs_from_file(args.tf_list, qc_data.index)
    else:
        print(f"    Discovering TFs from Enrichr: {args.tf_source}")
        qc_tfs = discover_tfs_from_enrichr(args.tf_source, qc_data.index)
    print(f"    TFs passing QC in matrix: {len(qc_tfs)}")
    with open(os.path.join(args.output, "qc_tf_list.txt"), "w") as handle:
        handle.write("\n".join(str(tf) for tf in qc_tfs) + "\n")
    if not qc_tfs:
        print("ERROR: No TFs passed QC. Exiting.")
        sys.exit(1)

    # ── 4/5. Build or load the WT network ────────────────────────────────
    # The cache key hashes every input/parameter that affects WT construction
    # (post-QC gene/cell set, CPM, PC/CP parameters, q, strict_lambda, seed,
    # rng_mode, and prior edges) so stale caches are never reused silently.
    cfg_hash = _wt_cache_fingerprint(qc_data, args, prior_network=prior_network)
    wt_name = (f"WT_tensor_{args.pc_method}_{args.td_method}"
               f"_k{args.td_k}_{cfg_hash}.csv.gz")
    wt_path = os.path.join(args.output, wt_name)
    wt = None
    if os.path.exists(wt_path) and not args.force_wt:
        print(f"\n[4/5] WT network already cached ({wt_name}), loading ...")
        cached = pd.read_csv(wt_path, index_col=0)
        expected_genes = [str(g) for g in qc_data.index]
        cached.index = cached.index.astype(str)
        cached.columns = cached.columns.astype(str)
        if list(cached.index) == expected_genes and list(cached.columns) == expected_genes:
            cached.index = qc_data.index
            cached.columns = qc_data.index
            wt = cached
            print(f"    Loaded WT network: {wt.shape}")
        else:
            print("    Cached WT gene labels do not match post-QC matrix; rebuilding ...")
    if wt is None:
        wt = build_wt_network(counts, args, prior_network=prior_network)
        wt.to_csv(wt_path, compression="gzip")
        print(f"    Saved: {wt_path}")

    # ── 5. Perturb the pending TFs ───────────────────────────────────────
    pending = []
    done_count = 0
    for tf in qc_tfs:
        tf_token = _safe_token(tf)
        reg_path = os.path.join(
            args.output, tf_token, f"knockout_{tf_token}_d_regulation.csv"
        )
        if not args.no_resume and os.path.exists(reg_path):
            done_count += 1
        else:
            pending.append(tf)
    print(f"\n    Already done: {done_count}  |  Pending: {len(pending)}")
    if not pending:
        print("Nothing to do.")
        return

    # Reuse the pipeline class for the heat kernel / direction kernel, but with
    # the already-built WT network (prepare() caches on self.wt_tensor).
    sc = scTenifoldKnkCUDA(
        data=qc_data,
        ko_genes=None,
        transcriptome_wide=True,
        ma_method=args.ma_method,
        ma_heat_t=args.heat_t,
        direction=args.direction,
        direction_t=args.direction_t,
        regress_lib_size=args.regress_lib_size,
        empirical_null=args.empirical_null,
        cpm=args.cpm,
        pc_method=args.pc_method,
        td_method=args.td_method,
        td_k=args.td_k,
        strict_lambda=args.strict_lambda,
        prior_network=prior_network,
        check_mem=args.check_mem,
        ma_dim=args.ma_dim,
        n_nets=args.n_nets,
        n_samp_cells=args.n_samp_cells,
        n_comp=args.n_comp,
        q=args.q_thresh,
        random_state=args.seed, rng_mode=args.rng_mode,
    )
    sc.qc_counts = qc_data
    sc.wt_tensor = wt

    print(f"\n[6] Computing TF perturbation profiles ({args.ma_method}) ...")
    t0 = time.perf_counter()
    tw = sc.run_transcriptome_wide(target_genes=pending)
    print(f"    Profiles ready in {time.perf_counter()-t0:.1f}s")

    direction_scores = (tw.metadata.get("direction_scores")
                        if isinstance(tw.metadata, dict) else None)
    noise_levels = (tw.metadata.get("noise_levels")
                    if isinstance(tw.metadata, dict) else None)

    # ── 6. Differential regulation + enrichment per TF ───────────────────
    results_summary = {}
    failed = []
    log_lines = []
    t_start = time.perf_counter()

    for i, tf in enumerate(pending):
        tf_token = _safe_token(tf)
        tf_dir = os.path.join(args.output, tf_token)
        print(f"\n{'=' * 70}")
        print(f"  [{i+1}/{len(pending)}] KO: {tf}")
        print(f"{'=' * 70}")
        try:
            t0 = time.perf_counter()
            if (wt.loc[tf].to_numpy() != 0).sum() == 0:
                warnings.warn(
                    f"{tf} has no outgoing edges in the WT network; the knockout "
                    "does not change the network and differential regulation "
                    "results reflect only numerical noise.",
                    UserWarning,
                )
            distances = tw.distances.loc[tf]
            if noise_levels is not None and tf in noise_levels.index:
                noise_level = float(noise_levels.loc[tf])
            else:
                noise_level = float(
                    np.sqrt(np.finfo(float).eps) * np.max(np.abs(distances.to_numpy()))
                )
            score = (direction_scores.loc[tf]
                     if direction_scores is not None else None)
            d_reg = differential_regulation_from_distances(
                distances,
                gene_names=list(distances.index),
                ko_genes=[tf],
                noise_level=noise_level,
                empirical_null=args.empirical_null,
                direction=score,
            )
            print(f"    [DR] {time.perf_counter()-t0:.1f}s")

            os.makedirs(tf_dir, exist_ok=True)
            reg_path = os.path.join(tf_dir, f"knockout_{tf_token}_d_regulation.csv")
            d_reg.to_csv(reg_path, index=False)

            n_sig = int((d_reg["adjusted_p-value"] < 0.05).sum())
            results_summary[str(tf)] = {"n_sig": n_sig, "n_total": len(d_reg)}
            log_lines.append(
                f"{tf}\t{n_sig}\t{len(d_reg)}\t{d_reg.iloc[0]['Gene']}\t"
                f"{d_reg.iloc[0]['p-value']:.2e}\t"
                f"{'OK' if not args.enrich else 'OK+ENRICH'}"
            )
            print(f"    Sig genes: {n_sig}/{len(d_reg)} (adj.p < 0.05)")

            if args.enrich:
                run_enrichment_all(
                    dreg_df=d_reg,
                    out_dir=os.path.join(tf_dir, "enrichment"),
                    gsea_libraries=args.gsea_libs,
                    ora_libraries=args.ora_libs,
                    verbose=True,
                )
            del d_reg
        except Exception as exc:
            print(f"    FAILED: {exc}")
            traceback.print_exc()
            failed.append(tf)
            log_lines.append(f"{tf}\t0\t0\tN/A\tN/A\tFAILED:{exc}")

        if (i + 1) % 5 == 0:
            with open(os.path.join(args.output, "batch_log.tsv"), "w") as handle:
                handle.write("TF\tn_sig\tn_total\ttop_gene\ttop_pval\tstatus\n")
                handle.write("\n".join(log_lines) + "\n")
            print(f"    [Log saved at {i+1}/{len(pending)}]")

    total_elapsed = time.perf_counter() - t_start

    # ── Final summary ────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  BATCH COMPLETE")
    print(f"  Finished:   {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Processed:  {len(pending) - len(failed)}/{len(pending)}")
    print(f"  Total DR time: {total_elapsed/3600:.1f}h ({total_elapsed:.0f}s)")
    if failed:
        print(f"  Failed TFs: {failed}")
    print(f"{'=' * 70}")

    with open(os.path.join(args.output, "batch_log.tsv"), "w") as handle:
        handle.write("TF\tn_sig\tn_total\ttop_gene\ttop_pval\tstatus\n")
        handle.write("\n".join(log_lines) + "\n")
    with open(os.path.join(args.output, "batch_summary.tsv"), "w") as handle:
        handle.write("TF\tn_sig\tn_total\n")
        for tf, info in sorted(results_summary.items()):
            handle.write(f"{tf}\t{info['n_sig']}\t{info['n_total']}\n")

    print(f"\n  Log:     {os.path.join(args.output, 'batch_log.tsv')}")
    print(f"  Summary: {os.path.join(args.output, 'batch_summary.tsv')}")
    print("\n  Done.")


if __name__ == "__main__":
    main()
