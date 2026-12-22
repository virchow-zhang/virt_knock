"""Synthetic cross-language regression. Replay only random draws, never results."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from virt_knock import core, tensor
from virt_knock.core import manifold_alignment, scTenifoldKnkCUDA


def test_directed_alignment_permutation_and_residual():
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, (100, 100)) * (rng.random((100, 100)) < .1)
    np.fill_diagonal(x, 0)
    a = pd.DataFrame(x)
    b = a.copy()
    b.iloc[0] = 0
    z = manifold_alignment(a, b, d=2, verbose=False)
    rev = manifold_alignment(a.iloc[::-1, ::-1], b.iloc[::-1, ::-1], d=2, verbose=False)
    # Eigenvectors can flip sign. Check the distances used downstream.
    def distances(frame):
        values = frame.loc[z.index].values
        return np.linalg.norm(values[:100] - values[100:], axis=1)
    np.testing.assert_allclose(distances(z), distances(rev), atol=1e-10)
    # A triangular directed example with real simple low modes. Permutation
    # invariance alone would also pass for an incorrectly symmetrised matrix.
    a = pd.DataFrame([[0., .9, .2], [0., 0., .4], [0., 0., 0.]])
    b = a * .5
    v = manifold_alignment(a, b, d=2, verbose=False).values
    cross = np.eye(3) * .9 * ((a+1).values.sum() + (b+1).values.sum()) / 6
    w = np.block([[a.values+1, cross], [cross, b.values+1]])
    lap = np.diag(w.sum(0)) - w
    vals = np.linalg.eigvals(lap)
    target = np.sort(vals[vals.real > 1e-8])[:2]
    np.testing.assert_allclose(lap @ v, v * target, atol=1e-10)


def test_cpu_override_in_clean_process():
    subprocess.run([sys.executable, "-c",
                    "from virt_knock import core,heat,pcnet,tensor; "
                    "assert all(m.DEVICE.type=='cpu' for m in (core,heat,pcnet,tensor))"],
                   env=dict(os.environ, VIRT_KNOCK_DEVICE="cpu"), check=True)


R_DRIVER = """
library(Matrix)
library(MASS)
args <- commandArgs(TRUE)
for (root in args) {
    for (f in list.files(file.path(root, "R"), pattern="[.]R$", full.names=TRUE))
        source(f)
}
x <- as.matrix(read.csv("counts.csv", row.names=1, check.names=FALSE))
set.seed(1)
write.table(replicate(4, sample(seq_len(ncol(x)), 60, replace=TRUE)),
            "samples.txt", row.names=FALSE, col.names=FALSE)
set.seed(1)
write.table(rnorm((2*nrow(x)+4)*3), "init.txt", row.names=FALSE, col.names=FALSE)
for (route in c("heat","manifold")) {
    ans <- scTenifoldKnk(x, gKO="g00", nc_nNet=4, nc_nCells=60,
                        qc_removeOutlierCells=FALSE, nCores=1, seed=1,
                        ma_method=route)
    write.csv(as.matrix(ans$tensorNetworks$WT), paste0(route,"-wt.csv"))
    write.csv(ans$diffRegulation, paste0(route,"-dr.csv"), row.names=FALSE)
}
"""


def test_r_synthetic_pipeline(tmp_path):
    root = Path(os.getenv("SCTENIFOLDKNK_R_DIR",
                          Path(__file__).resolve().parents[2] / "_recon/scTenifoldKnk"))
    r = os.getenv("RSCRIPT") or shutil.which("Rscript")
    net = root.parent / "scTenifoldNet"
    if not r or not (root / "R/scTenifoldKnk.R").exists() or not (net / "R/pcNet.R").exists():
        pytest.skip("Requires scTenifoldKnk 2.0.0 and scTenifoldNet 1.4.3 R sources")
    x = pd.DataFrame(np.random.default_rng(42).poisson(80, (24, 80)),
                     index=[f"g{i:02d}" for i in range(24)])
    x.to_csv(tmp_path / "counts.csv")
    subprocess.run([r, "--vanilla", "-", str(net.resolve()), str(root.resolve())],
                   input=R_DRIVER, text=True, cwd=tmp_path, check=True)
    samples = np.loadtxt(tmp_path / "samples.txt", dtype=int).T - 1
    init = np.loadtxt(tmp_path / "init.txt")
    for route in ("heat", "manifold"):
        model = scTenifoldKnkCUDA(x, ["g00"], n_nets=4, n_samp_cells=60,
                                  ma_method=route, random_state=1,
                                  qc_kws={"remove_outlier_cells": False})
        draws = Mock()
        draws.choice.side_effect = list(samples)
        factors = Mock()
        factors.random.side_effect = [a.reshape((-1, 3), order="F")
                                      for a in np.split(init, [72, 144])]
        with (
            patch.object(tensor, "_check_random_state", return_value=factors),
            patch.object(core.np.random, "default_rng", return_value=draws),
        ):
            result = model.run().set_index("Gene").sort_index()
        wt = pd.read_csv(tmp_path / f"{route}-wt.csv", index_col=0)
        ref = pd.read_csv(tmp_path / f"{route}-dr.csv").set_index("gene").sort_index()
        pd.testing.assert_frame_equal(model.wt_tensor, wt, check_dtype=False, atol=1e-10)
        assert list(result.index) == list(ref.index)
        for key, col in [("Distance", "distance"), ("p-value", "p.value"),
                         ("adjusted_p-value", "p.adj")]:
            err = np.max(np.abs(result[key].values - ref[col].values))
            print(route, key, "max absolute difference", err)
            np.testing.assert_allclose(result[key], ref[col], atol=1e-7, rtol=1e-6)
