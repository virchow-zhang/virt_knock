#!/usr/bin/env python3
"""Cross-validate the Python ports against the scTenifoldKnk 2.0.0 R sources.

The R packages are loaded with ``source()`` on the reference files (no install
needed).  The script compares, on the same synthetic inputs:

* ``pcNet`` (scTenifoldNet 1.4.3 exact PC network)
* ``heatKernel`` / ``hkManifoldAlignment`` / ``knockoutDirection``
* ``dRegulation`` (manifold-alignment statistics, Box-Cox grid, noise rule)
* ``.drStatistics`` (heat-route statistics, predicted direction columns)
* ``perturbationMap`` (similarity/rank/percentile)

Usage::

    python scripts/validate_vs_r.py [--r-source DIR] [--rscript PATH]

``--r-source`` defaults to ``$SCTENIFOLDKNK_R_DIR`` or ``../_recon/scTenifoldKnk``
relative to the repository root; the scTenifoldNet 1.4.3 sources are expected
as its sibling ``../scTenifoldNet``.  Exit status is non-zero when any
comparison exceeds its tolerance.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from virt_knock.core import (  # noqa: E402
    differential_regulation,
    differential_regulation_from_distances,
)
from virt_knock.heat import (  # noqa: E402
    hk_manifold_alignment,
    knockout_direction,
)
from virt_knock.pcnet import pc_network_exact  # noqa: E402
from virt_knock.perturbation import perturbation_map  # noqa: E402


def find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\R\R-4.6.0\bin\Rscript.exe",
        r"C:\Program Files\R\R-4.5.0\bin\Rscript.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def run_r(script: str, rscript: str) -> None:
    result = subprocess.run(
        [rscript, "--vanilla", "-"],
        input=script, text=True, capture_output=True,
        encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Rscript failed (exit {result.returncode}):\n{result.stderr}"
        )


def write_matrix(path: Path, frame: pd.DataFrame, row_names: bool = True):
    frame.to_csv(path, index=row_names, float_format="%.17g")


def diff_report(name: str, python: np.ndarray, r: np.ndarray, tol: float):
    python = np.asarray(python, dtype=float)
    r = np.asarray(r, dtype=float)
    if python.shape != r.shape:
        raise AssertionError(f"{name}: shape {python.shape} != R {r.shape}")
    both_nan = np.isnan(python) & np.isnan(r)
    delta = np.abs(python - r)
    delta[both_nan] = 0.0
    worst = float(np.nanmax(delta)) if delta.size else 0.0
    status = "OK" if worst <= tol else "FAIL"
    print(f"  {name:<48s} max|py-R| = {worst:.3e}  {status}")
    if status == "FAIL":
        bad = np.unravel_index(np.nanargmax(delta), delta.shape)
        print(f"      python={python[bad]!r}  R={r[bad]!r}  at {bad}")
    return worst <= tol


def synthetic_counts(n_genes=24, n_cells=150, seed=7):
    rng = np.random.default_rng(seed)
    modules = rng.gamma(shape=2.0, scale=1.0, size=(3, n_cells))
    loadings = np.zeros((n_genes, 3))
    idx = np.arange(n_genes)
    loadings[idx, idx % 3] = rng.uniform(0.5, 2.0, size=n_genes)
    counts = rng.poisson(5.0 * loadings @ modules)
    genes = [f"g{i + 1}" for i in range(n_genes)]
    cells = [f"c{i + 1}" for i in range(n_cells)]
    return pd.DataFrame(counts, index=genes, columns=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r-source", default=os.environ.get(
        "SCTENIFOLDKNK_R_DIR", str(REPO_ROOT.parent / "_recon" / "scTenifoldKnk")))
    parser.add_argument("--rscript", default=find_rscript())
    args = parser.parse_args()

    r_dir = Path(args.r_source)
    if args.rscript is None or not (r_dir / "R" / "heatKernel.R").is_file():
        print(f"SKIP: Rscript or the scTenifoldKnk 2.0 sources not found "
              f"(r-source={r_dir})")
        return 0
    print(f"Rscript:  {args.rscript}")
    print(f"R sources: {r_dir}")

    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="virt_knock_r_parity_"))
    tmp_s = str(tmp).replace("\\", "/")  # R strings cannot contain raw backslashes
    try:
        # ── shared synthetic data ─────────────────────────────────────────
        counts = synthetic_counts()
        rng = np.random.default_rng(11)
        n = len(counts)
        wt = pd.DataFrame(rng.normal(0, 0.2, size=(n, n)),
                          index=counts.index, columns=counts.index)
        ma_genes = list(counts.index)
        ma = rng.normal(0, 1, size=(2 * len(ma_genes), 2))
        ma_frame = pd.DataFrame(
            ma,
            index=[f"X_{g}" for g in ma_genes] + [f"Y_{g}" for g in ma_genes],
            columns=["NLMA_1", "NLMA_2"],
        )
        direction = pd.Series(
            rng.normal(0, 1, size=len(ma_genes)), index=ma_genes)
        d_metric = np.abs(rng.normal(0.2, 0.15, size=len(ma_genes)))
        d_metric[0] = 2.0

        write_matrix(tmp / "counts.csv", counts, row_names=True)
        write_matrix(tmp / "wt.csv", wt, row_names=True)
        write_matrix(tmp / "ma.csv", ma_frame, row_names=True)
        pd.DataFrame({"gene": ma_genes,
                      "score": direction.to_numpy()}).to_csv(
            tmp / "direction.csv", index=False)
        pd.DataFrame({"gene": ma_genes, "distance": d_metric}).to_csv(
            tmp / "distances.csv", index=False)

        # ── R reference values ────────────────────────────────────────────
        r_root = str(r_dir).replace("\\", "/")
        r_net_root = str(r_dir.parent / "scTenifoldNet").replace("\\", "/")
        r_script = f"""
        suppressPackageStartupMessages(library(MASS))
        source(file.path('{r_root}', 'R', 'heatKernel.R'))
        source(file.path('{r_root}', 'R', 'dRegulation.R'))
        options(digits = 17)

        counts <- as.matrix(read.csv('{tmp_s}/counts.csv', row.names = 1, check.names = FALSE))
        wt <- as.matrix(read.csv('{tmp_s}/wt.csv', row.names = 1, check.names = FALSE))
        ma <- as.matrix(read.csv('{tmp_s}/ma.csv', row.names = 1, check.names = FALSE))
        dirDf <- read.csv('{tmp_s}/direction.csv', check.names = FALSE)
        direction <- setNames(dirDf$score, dirDf$gene)
        distDf <- read.csv('{tmp_s}/distances.csv', check.names = FALSE)

        H <- heatKernel(wt, t = 3)
        write.csv(H, '{tmp_s}/r_heat.csv')

        gKO <- list(c('g1'), c('g2', 'g5'))
        D <- hkManifoldAlignment(wt, counts, gKO = gKO, t = 10)
        write.csv(D, '{tmp_s}/r_hk.csv')

        S <- knockoutDirection(counts, gKO = list(c('g1'), c('g2', 'g5')), t = 5)
        write.csv(S, '{tmp_s}/r_direction.csv')

        DR <- dRegulation(ma, gKO = 'g1', direction = direction)
        write.csv(DR, '{tmp_s}/r_dr.csv', row.names = FALSE)

        maGenes <- sub('^X_', '', rownames(ma)[grepl('^X_', rownames(ma))])
        DRS <- .drStatistics(distDf$distance, maGenes, maGenes == 'g1',
                             noiseLevel = sqrt(.Machine$double.eps) * max(distDf$distance),
                             direction = direction)
        write.csv(DRS, '{tmp_s}/r_dr_heat.csv', row.names = FALSE)
        """
        run_r(r_script, args.rscript)

        # ── Python values ─────────────────────────────────────────────────
        from virt_knock.heat import heat_kernel

        H_py = heat_kernel(wt, t=3)
        D_py = hk_manifold_alignment(wt, counts, gKO=[["g1"], ["g2", "g5"]], t=10)
        S_py = knockout_direction(counts, gKO=[["g1"], ["g2", "g5"]], t=5)
        dr_py = differential_regulation(
            ma_frame, ko_genes=["g1"], direction=direction.to_numpy())
        dr_heat_py = differential_regulation_from_distances(
            d_metric, gene_names=ma_genes, ko_genes=["g1"],
            noise_level=float(np.sqrt(np.finfo(float).eps) * np.max(d_metric)),
            direction=direction.to_numpy())

        # ── comparisons ───────────────────────────────────────────────────
        r_heat = pd.read_csv(tmp / "r_heat.csv", index_col=0)
        ok &= diff_report("heatKernel(t=3)",
                          H_py, r_heat.loc[wt.index, wt.columns].to_numpy(), 1e-10)

        r_hk = pd.read_csv(tmp / "r_hk.csv", index_col=0)
        common_rows = [i for i in D_py.index if i in r_hk.index]
        common_cols = [c for c in D_py.columns if c in r_hk.columns]
        ok &= diff_report("hkManifoldAlignment",
                          D_py.loc[common_rows, common_cols].to_numpy(),
                          r_hk.loc[common_rows, common_cols].to_numpy(), 1e-10)

        r_direction_ref = pd.read_csv(tmp / "r_direction.csv", index_col=0)
        ok &= diff_report("knockoutDirection",
                          S_py.loc[r_direction_ref.index, r_direction_ref.columns].to_numpy(),
                          r_direction_ref.to_numpy(), 1e-10)

        r_dr = pd.read_csv(tmp / "r_dr.csv")
        r_dr = r_dr.set_index("gene")
        ordered = dr_py.set_index("Gene")
        ok &= diff_report("dRegulation:distance",
                          ordered.loc[r_dr.index, "Distance"].to_numpy(),
                          r_dr["distance"].to_numpy(), 1e-12)
        ok &= diff_report("dRegulation:Z",
                          ordered.loc[r_dr.index, "Z"].to_numpy(),
                          r_dr["Z"].to_numpy(), 1e-8)
        ok &= diff_report("dRegulation:FC",
                          ordered.loc[r_dr.index, "FC"].to_numpy(),
                          r_dr["FC"].to_numpy(), 1e-10)
        ok &= diff_report("dRegulation:p.value",
                          ordered.loc[r_dr.index, "p-value"].to_numpy(),
                          r_dr["p.value"].to_numpy(), 1e-10)
        ok &= diff_report("dRegulation:p.adj",
                          ordered.loc[r_dr.index, "adjusted_p-value"].to_numpy(),
                          r_dr["p.adj"].to_numpy(), 1e-10)
        ok &= diff_report("dRegulation:directionScore",
                          ordered.loc[r_dr.index, "directionScore"].to_numpy(),
                          r_dr["directionScore"].to_numpy(), 1e-10)

        r_drh = pd.read_csv(tmp / "r_dr_heat.csv").set_index("gene")
        ordered_h = dr_heat_py.set_index("Gene")
        ok &= diff_report("heat route:Z",
                          ordered_h.loc[r_drh.index, "Z"].to_numpy(),
                          r_drh["Z"].to_numpy(), 1e-8)
        ok &= diff_report("heat route:p.value",
                          ordered_h.loc[r_drh.index, "p-value"].to_numpy(),
                          r_drh["p.value"].to_numpy(), 1e-10)

        # ── exact PC network (scTenifoldNet 1.4.3 pcNet) ─────────────────
        if not (r_dir.parent / "scTenifoldNet" / "R" / "pcNet.R").is_file():
            print("  SKIP pcNet (scTenifoldNet 1.4.3 sources not found)")
        else:
            write_matrix(tmp / "pc_counts.csv", counts, row_names=True)
            run_r(f"""
            source(file.path('{r_net_root}', 'R', 'pcNet.R'))
            X <- as.matrix(read.csv('{tmp_s}/pc_counts.csv', row.names = 1,
                                    check.names = FALSE))
            net <- pcNet(X, nComp = 3, scaleScores = TRUE, symmetric = FALSE,
                         q = 0.9, verbose = FALSE, nCores = 1)
            write.csv(as.matrix(net), '{tmp_s}/r_pcnet.csv')
            """, args.rscript)
            pc_py = pc_network_exact(
                counts, n_comp=3, q=0.9, scale_scores=True, symmetric=False,
                gene_names=counts.index,
            )
            r_pc = pd.read_csv(tmp / "r_pcnet.csv", index_col=0)
            common = [g for g in counts.index
                      if g in r_pc.index and g in r_pc.columns]
            ok &= diff_report(
                "pcNet (exact) network",
                pd.DataFrame(pc_py, index=counts.index, columns=counts.index)
                .loc[common, common].to_numpy(),
                r_pc.loc[common, common].to_numpy(),
                1e-8,
            )

            # prior-network variant
            prior = pd.DataFrame({
                "regulators": [counts.index[1], counts.index[2],
                               counts.index[2], "notAGene"],
                "targets": [counts.index[5], counts.index[7],
                            counts.index[7], counts.index[1]],
            })
            prior.to_csv(tmp / "prior.csv", index=False)
            run_r(f"""
            source(file.path('{r_net_root}', 'R', 'pcNet.R'))
            X <- as.matrix(read.csv('{tmp_s}/pc_counts.csv', row.names = 1,
                                    check.names = FALSE))
            prior <- read.csv('{tmp_s}/prior.csv', check.names = FALSE)
            net <- pcNet(X, nComp = 3, scaleScores = TRUE, symmetric = FALSE,
                         q = 0.9, verbose = FALSE, nCores = 1,
                         priorNetwork = prior)
            write.csv(as.matrix(net), '{tmp_s}/r_pcnet_prior.csv')
            """, args.rscript)
            py_prior = pc_network_exact(
                counts, n_comp=3, q=0.9, scale_scores=True, symmetric=False,
                gene_names=counts.index, prior_network=prior,
            )
            r_prior = pd.read_csv(tmp / "r_pcnet_prior.csv", index_col=0)
            ok &= diff_report(
                "pcNet with priorNetwork",
                pd.DataFrame(py_prior, index=counts.index,
                             columns=counts.index).loc[common, common].to_numpy(),
                r_prior.loc[common, common].to_numpy(),
                1e-8,
            )

        # ── perturbationMap ───────────────────────────────────────────────
        n_ko, n_gene = 15, 40
        rng2 = np.random.default_rng(3)
        dist = pd.DataFrame(rng2.random((n_ko, n_gene)),
                            index=[f"k{i}" for i in range(n_ko)],
                            columns=[f"g{i}" for i in range(n_gene)])
        dirs = pd.DataFrame(rng2.choice([-1.0, 0.0, 1.0], size=(n_ko, n_gene)),
                            index=dist.index, columns=dist.columns)
        sig = pd.Series(rng2.normal(size=n_gene), index=dist.columns)
        write_matrix(tmp / "pm_dist.csv", dist, row_names=True)
        write_matrix(tmp / "pm_dir.csv", dirs, row_names=True)
        pd.DataFrame({"gene": sig.index, "score": sig.to_numpy()}).to_csv(
            tmp / "pm_sig.csv", index=False)
        run_r(f"""
        source(file.path('{str(r_dir).replace(chr(92), "/")}', 'R', 'perturbationMap.R'))
        D <- as.matrix(read.csv('{tmp_s}/pm_dist.csv', row.names = 1, check.names = FALSE))
        S <- as.matrix(read.csv('{tmp_s}/pm_dir.csv', row.names = 1, check.names = FALSE))
        sigDf <- read.csv('{tmp_s}/pm_sig.csv', check.names = FALSE)
        sig <- setNames(sigDf$score, sigDf$gene)
        out <- perturbationMap(list(perturbationDistances = D,
                                    perturbationDirections = S),
                               signature = sig, plot = FALSE)
        write.csv(out, '{tmp_s}/r_pm.csv', row.names = FALSE)
        """, args.rscript)
        pm_py = perturbation_map(dist, dirs, sig, plot=False)
        r_pm = pd.read_csv(tmp / "r_pm.csv")
        r_pm = r_pm.set_index("gene")
        ok &= diff_report("perturbationMap:similarity",
                          pm_py.set_index("gene").loc[r_pm.index, "similarity"].to_numpy(),
                          r_pm["similarity"].to_numpy(), 1e-10)
        ok &= diff_report("perturbationMap:rank",
                          pm_py.set_index("gene").loc[r_pm.index, "rank"].to_numpy(),
                          r_pm["rank"].to_numpy(), 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nALL COMPARISONS PASSED" if ok else "\nSOME COMPARISONS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
