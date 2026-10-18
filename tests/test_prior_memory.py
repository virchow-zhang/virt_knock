"""Tests for prior-network support and the memory check (v0.6.0)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from virt_knock.memory import check_memory
from virt_knock.pcnet import pc_network_exact
from virt_knock.prior import (
    apply_prior_filter,
    build_prior_matrix,
    read_prior_network,
)


def _small_counts(n_genes=12, n_cells=30, seed=1):
    rng = np.random.default_rng(seed)
    return rng.poisson(5.0, size=(n_genes, n_cells)).astype(float)


def test_build_prior_matrix_counts_duplicates_and_ignores_unknown():
    names = ["g1", "g2", "g3"]
    prior = pd.DataFrame(
        {"regulators": ["g1", "g1", "g3", "unknown"],
         "targets": ["g2", "g2", "g1", "g2"]}
    )
    counts = build_prior_matrix(prior, names)
    assert counts[0, 1] == 2.0          # g1 -> g2 listed twice
    assert counts[2, 0] == 1.0          # g3 -> g1
    assert counts.sum() == 3.0          # unknown edge ignored
    # constant-gene mask restricts the matrix
    used = np.array([True, False, True])
    restricted = build_prior_matrix(prior, names, used=used)
    assert restricted.shape == (2, 2)
    assert restricted[1, 0] == 1.0      # g3 -> g1 becomes index (1, 0)


def test_apply_prior_filter_restores_prior_edges_only():
    network = np.array([[0.0, 0.1, 0.9],
                        [0.2, 0.0, 0.3],
                        [0.4, 0.5, 0.0]])
    prior_counts = np.zeros_like(network)
    prior_counts[0, 1] = 1.0
    out = apply_prior_filter(network.copy(), 0.5, prior_counts)
    # q=0.5 keeps roughly the top half; the prior edge (0,1) must survive
    assert out[0, 1] != 0.0
    # no filter -> unchanged
    np.testing.assert_allclose(apply_prior_filter(network.copy(), 0.0, prior_counts),
                               network)
    np.testing.assert_allclose(apply_prior_filter(network.copy(), 1.0, prior_counts),
                               network)


def test_build_pc_networks_accepts_prior_network():
    from virt_knock.core import build_pc_networks

    counts = _small_counts(70, 50, seed=2)
    names = [f"g{i}" for i in range(counts.shape[0])]
    frame = pd.DataFrame(counts, index=names)
    prior = pd.DataFrame({"regulators": ["g1"], "targets": ["g2"]})
    for method in ("exact", "randomized"):
        nets = build_pc_networks(
            frame, n_nets=1, n_samp_cells=None, q=0.8, method=method,
            prior_network=prior, verbose=False,
        )
        assert nets[0][1, 2] != 0.0, method


def test_prior_network_matches_r_source():
    """Compare against scTenifoldNet 1.4.3 pcNet with priorNetwork."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    rscript = shutil.which("Rscript")
    r_source = (Path(__file__).resolve().parents[1].parent / "_recon"
                / "scTenifoldNet" / "R" / "pcNet.R")
    if rscript is None or not r_source.is_file():
        pytest.skip("Rscript or scTenifoldNet 1.4.3 source not available")

    rng = np.random.default_rng(3)
    counts = rng.poisson(5.0, size=(12, 35)).astype(float)
    names = [f"g{i}" for i in range(12)]
    prior = pd.DataFrame(
        {"regulators": ["g0", "g2", "g2", "nope"],
         "targets": ["g5", "g7", "g7", "g1"]}
    )
    py = pc_network_exact(
        counts, n_comp=3, q=0.8, scale_scores=True, symmetric=False,
        gene_names=names, prior_network=prior,
    )

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.DataFrame(counts, index=names).to_csv(tmp / "counts.csv")
        prior.to_csv(tmp / "prior.csv", index=False)
        script = f"""
        source('{str(r_source).replace(chr(92), "/")}')
        X <- as.matrix(read.csv('{str(tmp / "counts.csv").replace(chr(92), "/")}',
                                row.names = 1, check.names = FALSE))
        prior <- read.csv('{str(tmp / "prior.csv").replace(chr(92), "/")}',
                          check.names = FALSE)
        net <- pcNet(X, nComp = 3, scaleScores = TRUE, symmetric = FALSE,
                     q = 0.8, verbose = FALSE, nCores = 1,
                     priorNetwork = prior)
        write.csv(as.matrix(net), '{str(tmp / "r.csv").replace(chr(92), "/")}')
        """
        result = subprocess.run([rscript, "--vanilla", "-"], input=script,
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        expected = pd.read_csv(tmp / "r.csv", index_col=0)
    expected = expected.loc[names, names].to_numpy()
    np.testing.assert_allclose(py, expected, atol=1e-8)


def test_read_prior_network_with_and_without_header(tmp_path):
    with_header = tmp_path / "prior_header.tsv"
    with_header.write_text("regulators\ttargets\ng1\tg2\ng3\tg4\n")
    frame = read_prior_network(str(with_header), sep="\t")
    assert list(frame.columns) == ["regulators", "targets"]
    assert frame.shape == (2, 2)

    without_header = tmp_path / "prior_no_header.tsv"
    without_header.write_text("g1\tg2\ng3\tg4\n")
    frame = read_prior_network(str(without_header), sep="\t")
    assert frame.shape == (2, 2)
    assert frame.iloc[0].tolist() == ["g1", "g2"]


def test_check_memory_model_and_warning(monkeypatch):
    result = check_memory(2000, n_nets=10, n_conditions=1, warn=False)
    # model: 2.0e8 + (29.3 * 10 + 43.5) * 2000**2
    expected = 2.0e8 + (29.3 * 10 + 43.5) * 2000 ** 2
    assert result["required"] == pytest.approx(expected)
    assert result["required"] > 0

    import virt_knock.memory as memory

    monkeypatch.setattr(memory, "available_memory", lambda: (1e6, 2e6))
    with pytest.warns(UserWarning, match="Estimated peak memory"):
        small = check_memory(5000, n_nets=10)
    assert small["available"] == 1e6
    monkeypatch.setattr(memory, "available_memory", lambda: (1e15, 2e15))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_memory(1000, n_nets=10)
    with pytest.raises(ValueError):
        check_memory(1000, n_conditions=3)
