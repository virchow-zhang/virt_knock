#!/usr/bin/env python3
"""Batch TF virtual knockout pipeline.

Runs QC once, builds shared PC networks & WT tensor (cached), then loops over
all QC-passing TFs: virtual knockout → manifold alignment → differential
regulation → enrichment (GSEA + ORA).

Resume-friendly: skips TFs already processed.

Examples:
  # Use a TF list file
  python examples/batch_tf_knockout.py \\
      --matrix expr_matrix.csv.gz \\
      --output ./output_batch \\
      --tf-list tf_list.txt

  # Auto-download TFs from Enrichr libraries
  python examples/batch_tf_knockout.py \\
      --matrix expr_matrix.csv.gz \\
      --output ./output_batch \\
      --tf-source TRRUST_Transcription_Factors_2019 ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X
"""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import os
import sys
import traceback
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from virt_knock import core, enrichment
from virt_knock import (
    run_qc,
    iter_pc_networks,
    tensor_decompose_mean,
    prepare_wt,
    __version__,
    virtual_knockout,
    manifold_alignment,
    differential_regulation,
    run_enrichment_all,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Batch TF virtual knockout pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out -l tfs.txt
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out --no-enrich
  python examples/batch_tf_knockout.py -m expr.csv.gz -o ./out \\
      --tf-source TRRUST_Transcription_Factors_2019
        """,
    )
    p.add_argument("-m", "--matrix", required=True,
                   help="Path to expression matrix CSV/CSV.GZ (genes x cells)")
    p.add_argument("--cells-in-rows", action="store_true", help="Transpose cells x genes input")
    p.add_argument("-o", "--output", required=True,
                   help="Output directory")
    p.add_argument("-l", "--tf-list",
                   help="Path to TF list file (one gene symbol per line). "
                        "If omitted, TFs are discovered via --tf-source.")
    p.add_argument("--tf-source", nargs="+",
                   default=["TRRUST_Transcription_Factors_2019",
                            "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
                            "ENCODE_TF_ChIP-seq_2015"],
                   help="Enrichr library names for TF discovery (default: TRRUST + ENCODE/ChEA + ENCODE 2015)")
    p.add_argument("--no-enrich", dest="enrich", action="store_false", default=True,
                   help="Skip enrichment analysis")
    p.add_argument("--gsea-libs", nargs="+",
                   default=["GO_Biological_Process_2023", "KEGG_2021_Human", "Reactome_2022"],
                   help="GSEA library names (default: GO_BP + KEGG_Human + Reactome)")
    p.add_argument("--ora-libs", nargs="+",
                   default=["GO_Biological_Process_2023", "KEGG_2021_Human", "Reactome_2022"],
                   help="ORA library names")
    p.add_argument("-n", "--n-nets", type=int, default=10,
                   help="Number of bootstrap PC networks (default: 10)")
    p.add_argument("-s", "--n-samp-cells", type=int, default=None,
                   help="Cells per subsample; omit for all cells (default)")
    p.add_argument("--pc-solver", choices=["svd", "gram"], default="svd",
                        help="PC regression solver (gram is experimental)")
    p.add_argument("--n-comp", type=int, default=3,
                   help="PC components per gene regression (default: 3)")
    p.add_argument("--q-thresh", type=float, default=0.95,
                   help="Quantile threshold for edge pruning (default: 0.95)")
    p.add_argument("--min-lib-size", type=float, default=1000,
                   help="Min library size per cell (default: 1000)")
    p.add_argument("--min-percent", type=float, default=0.01,
                   help="Min fraction of cells expressing a gene (default: 0.01)")
    p.add_argument("--min-exp-avg", type=float, default=0.01,
                   help="Min mean expression (default: 0.01)")
    p.add_argument("--ma-dim", type=int, default=2,
                   help="Manifold alignment dimension (default: 2)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-resume", action="store_true",
                   help="Force re-run all TFs (ignore cached results)")
    p.add_argument("--force-wt", action="store_true",
                   help="Force rebuild WT tensor (ignore cache)")
    return p.parse_args()


def discover_tfs_from_enrichr(library_names, qc_genes):
    """Download TF gene sets from Enrichr and cross-reference with QC genes."""
    import gseapy

    tf_set = set()
    for lib_name in library_names:
        try:
            lib = gseapy.parser.get_library(name=lib_name)
            for key in lib:
                tf_name = key.split(" ")[0].upper()
                tf_set.add(tf_name)
            print(f"    {lib_name}: {len(lib)} entries → {len(tf_set)} unique TFs")
        except Exception as e:
            print(f"    {lib_name} download failed: {e}")

    qc_upper = {g.upper(): g for g in qc_genes}
    qc_tfs = sorted(qc_upper[tf] for tf in sorted(tf_set) if tf in qc_upper)
    return qc_tfs


def load_tfs_from_file(tf_path, qc_genes):
    """Load TF list from file and cross-reference with QC genes."""
    with open(tf_path) as f:
        all_tfs = sorted(set(line.strip() for line in f if line.strip()))
    qc_lower = {g.lower(): g for g in qc_genes}
    qc_tfs = [qc_lower[tf.lower()] for tf in all_tfs if tf.lower() in qc_lower]
    return qc_tfs


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_state(path):
    try:
        state = json.loads(path.read_text())
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(path)


def write_csv(frame, path, **kwargs):
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, **kwargs)
    tmp.replace(path)


def save_summary(out, rows):
    table = pd.DataFrame(rows, columns=["TF", "n_sig", "n_total", "top_gene", "top_pval", "status"])
    write_csv(table, out / "batch_log.tsv", sep="\t", index=False)
    summary = table.dropna(subset=["n_total"])[["TF", "n_sig", "n_total"]].astype(
        {"n_sig": int, "n_total": int}
    )
    write_csv(summary, out / "batch_summary.tsv", sep="\t", index=False)


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # ── Header ────────────────────────────────────────────────────────────
    print("=" * 70)
    print("  Batch TF Virtual Knockout Pipeline")
    print("  scTenifoldKnk - CUDA Native")
    print("=" * 70)
    print(f"  Started:     {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Matrix:      {args.matrix}")
    print(f"  Output:      {args.output}")
    print(f"  N nets:      {args.n_nets}")
    print(f"  N samp:      {'ALL' if args.n_samp_cells is None else args.n_samp_cells}")
    print(f"  Enrichment:  {'ON' if args.enrich else 'OFF'}")

    # ── 1. Load ───────────────────────────────────────────────────────────
    print("\n[1] Loading expression matrix ...")
    input_sha = fingerprint(args.matrix)
    data = pd.read_csv(args.matrix, index_col=0)
    if args.cells_in_rows:
        data = data.T
    if not data.index.is_unique or data.index.hasnans:
        raise ValueError("Gene symbols must be unique and non-missing")
    data.index = data.index.astype(str)
    print(f"    Loaded: {data.shape[0]:,} genes x {data.shape[1]:,} cells")

    # ── 2. QC ─────────────────────────────────────────────────────────────
    print("\n[2] Running QC ...")
    qc_kws = {
        "min_lib_size": args.min_lib_size,
        "remove_outlier_cells": True,
        "min_percent": args.min_percent,
        "min_exp_avg": args.min_exp_avg,
    }
    qc_data = run_qc(data, **qc_kws)
    print(f"    QC result: {qc_data.shape[0]:,} genes x {qc_data.shape[1]:,} cells")
    del data

    qc_matrix_path = os.path.join(args.output, "qc_expression_matrix.csv.gz")
    qc_data.to_csv(qc_matrix_path, compression="gzip")
    print(f"    Saved QC matrix: {qc_matrix_path}")

    # ── 3. Identify TFs ───────────────────────────────────────────────────
    print("\n[3] Identifying transcription factors ...")

    if args.tf_list:
        print(f"    Loading TFs from: {args.tf_list}")
        qc_tfs = load_tfs_from_file(args.tf_list, qc_data.index)
    else:
        print(f"    Discovering TFs from Enrichr: {args.tf_source}")
        qc_tfs = discover_tfs_from_enrichr(args.tf_source, qc_data.index)

    print(f"    TFs passing QC in matrix: {len(qc_tfs)}")

    with open(os.path.join(args.output, "qc_tf_list.txt"), "w") as f:
        for t in qc_tfs:
            f.write(t + "\n")

    if not qc_tfs:
        print("ERROR: No TFs passed QC. Exiting.")
        sys.exit(1)

    print(f"    First 30 TFs: {qc_tfs[:30]}")

    out = Path(args.output)
    wt_path = out / "WT_tensor.csv.gz"
    manifest = out / "WT_manifest.json"
    config = {
        "matrix_sha256": input_sha, "cells_in_rows": args.cells_in_rows,
        "qc": qc_kws, "n_nets": args.n_nets, "n_samp_cells": args.n_samp_cells,
        "pc_solver": args.pc_solver, "n_comp": args.n_comp, "q": args.q_thresh, "seed": args.seed,
        "version": __version__, "core_sha256": fingerprint(core.__file__),
    }
    saved = read_state(manifest)
    if (not args.force_wt and saved.get("config") == config and saved.get("generation")
            and wt_path.exists() and saved.get("sha256") == fingerprint(wt_path)):
        print("Loading verified WT cache")
        wt_tensor = pd.read_csv(wt_path, index_col=0)
        wt_tensor.index = wt_tensor.index.astype(str)
        wt_tensor = wt_tensor.astype("float32")
    else:
        networks = iter_pc_networks(
            qc_data, n_nets=args.n_nets, n_samp_cells=args.n_samp_cells,
            pc_solver=args.pc_solver, n_comp=args.n_comp, q=args.q_thresh, random_state=args.seed,
        )
        averaged = tensor_decompose_mean(networks, qc_data.index)
        del networks
        wt_tensor = prepare_wt(averaged)
        del averaged
        write_csv(wt_tensor, wt_path, compression="gzip")
        saved = {"config": config, "generation": uuid4().hex, "sha256": fingerprint(wt_path)}
        write_state(manifest, saved)

    # A new WT invalidates every descendant, even for TFs omitted from this run.
    dr_key = {"wt": saved["generation"], "ma_dim": args.ma_dim}
    enrich_key = {"gsea": args.gsea_libs, "ora": args.ora_libs,
                  "code": fingerprint(enrichment.__file__)}
    rows, failed = [], []
    for i, tf in enumerate(dict.fromkeys(qc_tfs), start=1):
        if Path(tf).name != tf or tf in (".", ".."):
            raise ValueError(f"Invalid TF name: {tf!r}")
        folder = out / tf
        folder.mkdir(exist_ok=True)
        reg = folder / f"knockout_{tf}_d_regulation.csv"
        progress = folder / "progress.json"
        state = read_state(progress)
        row = {"TF": tf}
        print(f"[{i}/{len(qc_tfs)}] KO: {tf}")
        try:
            if (not args.no_resume and state.get("dr") == dr_key and reg.exists()
                    and state.get("sha256") == fingerprint(reg)):
                print("  Reusing verified differential regulation")
                dr = pd.read_csv(reg)
            else:
                ko = virtual_knockout(wt_tensor, [tf])
                ma = manifold_alignment(wt_tensor, ko, d=args.ma_dim)
                dr = differential_regulation(ma, ko_genes=[tf])
                del ma, ko
                write_csv(dr, reg, index=False)
                state = {"dr": dr_key, "sha256": fingerprint(reg)}
                write_state(progress, state)
            row.update(n_sig=int((dr["adjusted_p-value"] < 0.05).sum()), n_total=len(dr),
                       top_gene=dr.iloc[0]["Gene"], top_pval=dr.iloc[0]["p-value"], status="OK")
            if args.enrich and dr["Z"].nunique() <= 1:
                row["status"] = "OK+NO_SIGNAL"
            elif args.enrich:
                enrich_dir = folder / "enrichment"
                if state.get("enrichment") != enrich_key or not enrich_dir.is_dir():
                    run_enrichment_all(
                        dreg_df=dr, out_dir=str(enrich_dir), gsea_libraries=args.gsea_libs,
                        ora_libraries=args.ora_libs, verbose=True,
                    )
                    state["enrichment"] = enrich_key
                    write_state(progress, state)
                row["status"] = "OK+ENRICH"
        except Exception as exc:
            traceback.print_exc()
            failed.append(tf)
            row["status"] = f"FAILED: {exc}"
        rows.append(row)

    save_summary(out, rows)
    print(f"Completed {len(rows)-len(failed)}/{len(rows)} TFs")
    if failed:
        raise SystemExit(f"Failed TFs: {failed}")


if __name__ == "__main__":
    main()
