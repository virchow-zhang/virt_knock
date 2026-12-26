"""Command-line interface for virt_knock."""

import argparse
import os
import re
import sys
import time
from datetime import datetime

import pandas as pd

from .core import scTenifoldKnkCUDA


def _safe_token(text: str) -> str:
    """Sanitize a gene label for safe use inside a single filename/directory component."""
    cleaned = re.sub(r'[\\/:\x00]+', '_', str(text).strip())
    return cleaned.strip(" .") or "gene"


def _resolve_genes(requested, index):
    """Case-insensitive gene-name resolution; returns resolved + missing."""
    resolved, missing = [], []
    for gene in requested:
        if gene in index:
            resolved.append(gene)
        else:
            matches = [x for x in index if str(x).upper() == str(gene).upper()]
            if matches:
                print(f"  Note: '{gene}' -> '{matches[0]}'")
                resolved.append(matches[0])
            else:
                missing.append(gene)
    return resolved, missing


def _read_signature(path, sep):
    """Read a reference signature from a two-column gene/score file."""
    frame = pd.read_csv(path, sep=sep)
    if frame.shape[1] < 2:
        raise ValueError(
            "signature file must have gene names and scores (two columns); "
            f"got {frame.shape[1]} column(s) in {path}"
        )
    gene_col, score_col = frame.columns[0], frame.columns[1]
    series = pd.Series(
        pd.to_numeric(frame[score_col], errors="coerce").to_numpy(dtype=float),
        index=frame[gene_col].astype(str),
    )
    series = series.dropna()
    if series.empty:
        raise ValueError(f"signature file has no numeric scores: {path}")
    return series


def main():
    parser = argparse.ArgumentParser(
        prog="virt_knock",
        description="virt_knock - CUDA-native single-cell virtual gene knockout",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single knockout with direction of the response (scTenifoldKnk 2.0)
  virt_knock -i expr.tsv -g ETS1

  # Heat manifold alignment for one knockout
  virt_knock -i expr.tsv -g ETS1 --ma-method heat

  # Transcriptome-wide perturbation from one heat kernel
  virt_knock -i expr.tsv --transcriptome-wide

  # Transcriptome-wide for selected genes, ranked against a signature
  # (>=3 target genes: perturbation_map needs at least 3 knockout profiles)
  virt_knock -i expr.tsv --transcriptome-wide -g ETS1,FOXP3,GATA3 \\
      --signature disease_vs_control.tsv

  # Multi-gene knockout, no CPM (input already normalized), enrichment
  virt_knock -i expr.tsv -g ETS1,FOXP3 --no-cpm --enrich
""",
    )
    parser.add_argument("-i", "--input", required=True,
                        help="Path to expression matrix (tsv/csv, genes x cells)")
    parser.add_argument("-g", "--genes", default=None,
                        help="Gene name(s) to knock out (comma-separated). "
                             "Required unless --transcriptome-wide is used.")
    parser.add_argument("-o", "--output", default="./output",
                        help="Base output directory (timestamped by default)")
    parser.add_argument("--no-timestamp", action="store_true",
                        help="Do not append timestamp to output directory")
    parser.add_argument("--transcriptome-wide", action="store_true",
                        help="Perturb every gene (or the -g subset) separately")
    parser.add_argument("--ma-method", choices=["manifold", "heat"], default=None,
                        help="WT/KO comparison: 'manifold' or 'heat' "
                             "(default: manifold for single knockouts, "
                             "heat for transcriptome-wide)")
    parser.add_argument("--heat-t", type=float, default=10.0,
                        help="Diffusion time of the heat kernel (default: 10)")
    parser.add_argument("--direction", dest="direction", action="store_true",
                        default=True, help="Predict the direction (default: on)")
    parser.add_argument("--no-direction", dest="direction", action="store_false",
                        help="Do not predict the direction of the response")
    parser.add_argument("--direction-t", type=float, default=5.0,
                        help="Diffusion time of the direction kernel (default: 5)")
    parser.add_argument("--regress-lib-size", action="store_true",
                        help="Regress log library size out of expression before "
                             "the direction kernel (for data sets in which all "
                             "genes are predicted down)")
    parser.add_argument("--empirical-null", action="store_true",
                        help="Use the empirical null for p-values (locfdr-style "
                             "MLE, as in scTenifoldKnk's dr_empiricalNull)")
    parser.add_argument("--no-memory-check", dest="check_mem",
                        action="store_false", default=True,
                        help="Do not estimate/warn about peak memory after QC")
    parser.add_argument("--prior-network", default=None,
                        help="Two-column gene/network file (regulators, targets) "
                             "whose edges keep their weight through the q filter")
    parser.add_argument("--no-cpm", dest="cpm", action="store_false",
                        default=True,
                        help="Skip CPM normalization (input already normalized)")
    parser.add_argument("--signature", default=None,
                        help="Transcriptome-wide only: gene/score table used to "
                             "rank knockouts and draw a perturbation map")
    parser.add_argument("--enrich", action="store_true",
                        help="Run enrichment analysis (GSEA + ORA) after a "
                             "single knockout")
    parser.add_argument("--species", default=None,
                        choices=["human", "mouse"],
                        help="Species for enrichment databases (default: human)")
    parser.add_argument("-n", "--n-nets", type=int, default=10,
                        help="Number of bootstrap networks (default: 10)")
    parser.add_argument("-c", "--n-cells", type=int, default=500,
                        help="Cells per subsample (default: 500)")
    parser.add_argument("--all-cells", action="store_true",
                        help="Use all cells (no subsampling)")
    parser.add_argument("--no-bootstrap", action="store_true",
                        help="Use all cells in each network (no cell subsampling)")
    parser.add_argument("--n-comp", type=int, default=3,
                        help="PC components per gene regression (default: 3)")
    parser.add_argument("--pc-method", choices=["exact", "randomized"],
                        default="exact",
                        help="PC network solver: exact scTenifoldNet pcNet "
                             "(default) or the faster randomized approximation")
    parser.add_argument("--td-method", choices=["cp", "mean"], default="cp",
                        help="Tensor decomposition: CP (default, as "
                             "scTenifoldKnk) or bootstrap mean")
    parser.add_argument("--td-k", type=int, default=3,
                        help="CP rank (default: 3)")
    parser.add_argument("--td-max-iter", type=int, default=1000,
                        help="CP-ALS maximum iterations (default: 1000)")
    parser.add_argument("--td-max-error", type=float, default=1e-5,
                        help="CP-ALS stopping tolerance (default: 1e-5)")
    parser.add_argument("--td-n-decimal", type=int, default=3,
                        help="Decimals kept after CP reconstruction (default: 3)")
    parser.add_argument("--q", type=float, default=0.9,
                        help="Quantile threshold for edge pruning (default: 0.9, R default)")
    parser.add_argument("--strict-lambda", type=float, default=0.0,
                        help="Direction pruning strength (default: 0)")
    parser.add_argument("--ma-dim", type=int, default=2,
                        help="Manifold alignment dimension (default: 2)")
    parser.add_argument("--r-numerics", action="store_true",
                        help="Use R CPU spectral alignment for strict comparisons (requires Rscript)")
    parser.add_argument("--rng-mode", choices=["r", "numpy"], default="r",
                        help="R-compatible integer seeds (default) or legacy NumPy")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--min-lib-size", type=float, default=1000,
                        help="Min library size per cell (default: 1000)")
    parser.add_argument("--no-outlier-filter", dest="remove_outlier_cells",
                        action="store_false", default=True,
                        help="Do not remove library-size outlier cells (1.5 x IQR)")
    parser.add_argument("--max-mt-ratio", type=float, default=0.1,
                        help="Max mitochondrial read fraction per cell "
                             "(default: 0.1; -1 disables)")
    parser.add_argument("--min-percent", type=float, default=0.05,
                        help="Min fraction of cells expressing a gene (default: 0.05)")
    parser.add_argument("--min-exp-avg", type=float, default=0.05,
                        help="Min mean expression per gene when n_cells > 500 (default: 0.05)")
    parser.add_argument("--min-exp-sum", type=float, default=25.0,
                        help="Min total expression per gene when n_cells <= 500 (default: 25)")
    parser.add_argument("--sep", default="\t",
                        help="Field separator in the input file (default: tab)")

    args = parser.parse_args()

    if not args.transcriptome_wide and not args.genes:
        parser.error("-g/--genes is required unless --transcriptome-wide is used")
    if args.signature and not args.transcriptome_wide:
        parser.error("--signature can only be used with --transcriptome-wide")

    # Resolve arguments
    n_samp_cells = None if (args.all_cells or args.no_bootstrap) else args.n_cells
    n_nets = args.n_nets
    requested = ([g.strip() for g in args.genes.split(",") if g.strip()]
                 if args.genes else [])

    if args.transcriptome_wide and args.enrich:
        parser.error("--enrich is not supported together with --transcriptome-wide")

    # Defaults warning
    if not args.all_cells and not args.no_bootstrap and n_samp_cells <= 500:
        print(f"  [!] Subsampling {n_samp_cells} cells may miss KO gene effects.")
        print("      Consider --all-cells or a larger -c for robust results.")

    # Timestamped output directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.transcriptome_wide:
        tag = "transcriptome_wide" + ("_subset" if requested else "")
    else:
        tag = "_".join(_safe_token(g) for g in requested[:3])
    if not args.no_timestamp:
        args.output = os.path.join(args.output, f"{tag}_n{n_nets}_{ts}")

    print("=" * 62)
    print("  virt_knock - CUDA Virtual Gene Knockout (scTenifoldKnk 2.0 workflow)")
    print("=" * 62)
    print(f"  Input:      {args.input}")
    if args.transcriptome_wide:
        print(f"  Mode:       transcriptome-wide "
              f"({'all genes' if not requested else 'subset: ' + ', '.join(requested)})")
    else:
        print(f"  KO genes:   {requested}")
    print(f"  N networks: {n_nets}  |  "
          f"Cells/sample: {'ALL' if n_samp_cells is None else n_samp_cells}")
    print(f"  Alignment:  {args.ma_method or ('heat' if args.transcriptome_wide else 'manifold')}"
          f"  |  Direction: {'on' if args.direction else 'off'}")
    print(f"  Output:     {args.output}")
    if args.enrich:
        print(f"  Enrichment: GSEA + ORA ({args.species or 'human'}: GO, KEGG, Reactome)")
    print("=" * 62)

    # Load data
    print("\n[1] Loading data ...")
    sep = "\t" if args.sep.lower() in ("tab", "\\t", "\t") else args.sep
    data = pd.read_csv(args.input, sep=sep, index_col=0)
    print(f"  Loaded: {data.shape[0]} genes x {data.shape[1]} cells")

    # Resolve KO / target genes (case-insensitive)
    resolved, missing = _resolve_genes(requested, data.index) if requested else ([], [])
    if missing:
        print(f"  Warning: genes not found and skipped: {missing}")
    if requested and not resolved:
        # Never silently fall back to "all genes" in transcriptome-wide mode
        parser.error("none of the requested genes were found in the input "
                     f"matrix: {', '.join(missing)}")

    if args.signature and os.path.exists(args.signature):
        signature = _read_signature(args.signature, sep)
        print(f"  Signature: {len(signature)} genes from {args.signature}")
    elif args.signature:
        print(f"  ERROR: signature file not found: {args.signature}")
        sys.exit(1)
    else:
        signature = None

    if signature is not None:
        if not args.direction:
            parser.error(
                "--signature needs the predicted directions; "
                "remove --no-direction"
            )
        # perturbation_map needs at least 3 knockouts with a non-zero profile
        if requested and len(resolved) < 3:
            parser.error(
                "--signature requires at least 3 target genes (got "
                f"{len(resolved)}); perturbation_map needs >=3 knockouts"
            )

    prior_network = None
    if args.prior_network:
        if not os.path.exists(args.prior_network):
            print(f"  ERROR: prior-network file not found: {args.prior_network}")
            sys.exit(1)
        try:
            from .prior import read_prior_network

            prior_network = read_prior_network(args.prior_network, sep=sep)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"  Prior network: {len(prior_network)} edges from "
              f"{args.prior_network}")

    # Run pipeline
    sc = scTenifoldKnkCUDA(
        data=data,
        ko_genes=resolved or None,
        n_nets=n_nets,
        n_samp_cells=n_samp_cells,
        n_comp=args.n_comp,
        q=args.q,
        strict_lambda=args.strict_lambda,
        ma_dim=args.ma_dim,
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
        td_max_iter=args.td_max_iter,
        td_max_error=args.td_max_error,
        td_n_decimal=args.td_n_decimal,
        prior_network=prior_network,
        check_mem=args.check_mem,
        transcriptome_wide=args.transcriptome_wide,
        random_state=args.seed, rng_mode=args.rng_mode, r_numerics=args.r_numerics,
        qc_kws={
            "min_lib_size": args.min_lib_size,
            "remove_outlier_cells": args.remove_outlier_cells,
            "max_mt_ratio": (None if args.max_mt_ratio < 0
                             else args.max_mt_ratio),
            "min_percent": args.min_percent,
            "min_exp_avg": args.min_exp_avg,
            "min_exp_sum": args.min_exp_sum,
        },
    )

    os.makedirs(args.output, exist_ok=True)
    t0 = time.perf_counter()

    if args.transcriptome_wide:
        result = sc.run_transcriptome_wide(target_genes=resolved or None)
        distances_path = os.path.join(args.output, "perturbation_distances.csv")
        result.distances.to_csv(distances_path)
        print(f"\n  Perturbation distances saved to: {distances_path}")
        if result.directions is not None:
            directions_path = os.path.join(args.output, "perturbation_directions.csv")
            result.directions.to_csv(directions_path)
            print(f"  Perturbation directions saved to: {directions_path}")

        if signature is not None:
            from .perturbation import perturbation_map

            sig_path = os.path.join(args.output, "perturbation_map.png")
            table = perturbation_map(
                result.distances, result.directions, signature,
                genes=resolved or None, plot=True, save_path=sig_path,
            )
            table_path = os.path.join(args.output, "perturbation_map.csv")
            table.to_csv(table_path, index=False)
            print(f"\n  Top knockouts reproducing the signature:")
            print(table.head(10).to_string(index=False))
            print(f"\n  Perturbation map saved to: {sig_path}")
            print(f"  Ranking saved to: {table_path}")
    else:
        result = sc.run()
        gene_tag = "_".join(_safe_token(g) for g in resolved[:3])
        reg_path = os.path.join(args.output, f"knockout_{gene_tag}_d_regulation.csv")
        result.to_csv(reg_path, index=False)
        print(f"\n  Results saved to: {reg_path}")

        print(f"\n{'=' * 62}")
        print("  Top 20 differentially regulated genes:")
        print(f"{'=' * 62}")
        print(result.head(20).to_string())

        if args.enrich:
            from .enrichment import run_enrichment_all
            run_enrichment_all(
                dreg_df=result,
                out_dir=os.path.join(args.output, "enrichment"),
                species=args.species,
                verbose=True,
            )

    print(f"\n  Total wall time: {time.perf_counter() - t0:.1f}s")
