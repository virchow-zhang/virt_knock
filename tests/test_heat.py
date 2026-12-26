"""Tests for the scTenifoldKnk 2.0 heat-kernel features in ``virt_knock.heat``.

Mirrors ``scTenifoldKnk/tests/testthat/test-heat.R`` for the functions that
are exposed here (``heatKernel``, ``.logCPM``, ``.regressLibSize``,
``.kernelEffect``, ``hkManifoldAlignment``, ``knockoutDirection``). The
pipeline-level checks of the R test (``runKnk`` / ``diffRegulation``) belong
to ``core.py``/``cli.py`` and are covered elsewhere.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from virt_knock.heat import (
    DEVICE,
    heat_kernel,
    hk_manifold_alignment,
    kernel_effect,
    knockout_direction,
    log_cpm,
    regress_lib_size,
)

N_GENES = 60
N_CELLS = 600

# _recon/scTenifoldKnk/R/heatKernel.R relative to the repository root
REPO_ROOT = Path(__file__).resolve().parents[1]
R_SOURCE = (
    REPO_ROOT.parent / "_recon" / "scTenifoldKnk" / "R" / "heatKernel.R"
)
RSCRIPT = shutil.which("Rscript")


# ─── Helpers (same generator as the R test) ─────────────────────────────────

def simulate_modules(n_genes: int = N_GENES, n_cells: int = N_CELLS, seed: int = 1) -> pd.DataFrame:
    """Counts with three gene modules, as in ``test-heat.R``'s simulateModules."""
    rng = np.random.default_rng(seed)
    modules = rng.gamma(shape=2.0, scale=1.0, size=(3, n_cells))
    loadings = np.zeros((n_genes, 3))
    loadings[np.arange(n_genes), np.arange(n_genes) % 3] = rng.uniform(
        0.5, 2.0, size=n_genes
    )
    counts = rng.poisson(5.0 * (loadings @ modules))
    return pd.DataFrame(
        counts,
        index=[f"g{i}" for i in range(1, n_genes + 1)],
        columns=[f"c{i}" for i in range(1, n_cells + 1)],
    )


def module_of(gene: str) -> int:
    """R's ``moduleOf``: module number (1-3) of a ``g<i>`` gene."""
    return (int(gene[1:]) - 1) % 3 + 1


def _module_members(genes, module: int, exclude=()):
    return [
        gene
        for gene in genes
        if module_of(gene) == module and gene not in exclude
    ]


def _mean_log1p_cpm(counts: pd.DataFrame, gene: str) -> float:
    values = counts.loc[gene].to_numpy(dtype=np.float64)
    lib_size = counts.to_numpy(dtype=np.float64).sum(axis=0)
    return float(np.mean(np.log1p(values / lib_size * 1e6)))


@pytest.fixture(scope="module")
def module_counts() -> pd.DataFrame:
    return simulate_modules()


@pytest.fixture(scope="module")
def module_network(module_counts: pd.DataFrame) -> pd.DataFrame:
    """A stand-in WT network: gene-gene correlation of log1p(CPM) expression."""
    expression = log_cpm(module_counts)["L"]
    correlation = np.corrcoef(expression)
    return pd.DataFrame(
        correlation, index=module_counts.index, columns=module_counts.index
    )


# ─── heatKernel ────────────────────────────────────────────────────────────

def test_heat_kernel_identity_symmetry_and_eigendecomposition():
    rng = np.random.default_rng(1)
    names = list("abcdef")
    values = rng.normal(size=(6, 6))
    matrix = pd.DataFrame(values, index=names, columns=names)

    # t = 0 is the exact identity
    identity = heat_kernel(matrix, t=0)
    np.testing.assert_array_equal(identity, np.eye(6))

    kernel = heat_kernel(matrix, t=3)
    assert kernel.shape == (6, 6)
    assert kernel.dtype == np.float64
    assert np.all(np.isfinite(kernel))
    # H is symmetric
    assert np.max(np.abs(kernel - kernel.T)) < 1e-12
    # and matches the explicit R eigendecomposition of the symmetric part
    symmetric = (values + values.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(symmetric)
    reference = (
        eigvecs * np.exp(3.0 * (eigvals / eigvals.max() - 1.0))
    ) @ eigvecs.T
    np.testing.assert_allclose(kernel, reference, rtol=0, atol=1e-10)

    # symmetric=False accepts an already symmetric matrix ...
    symmetric_input = values + values.T
    explicit = heat_kernel(symmetric_input, t=2.5, symmetric=False)
    np.testing.assert_allclose(
        explicit, heat_kernel(symmetric_input, t=2.5), rtol=0, atol=1e-12
    )


def test_heat_kernel_input_errors():
    asymmetric = np.array([[0.0, 1.0], [2.0, 3.0]])
    with pytest.raises(ValueError):
        heat_kernel(asymmetric, t=-1)
    with pytest.raises(ValueError):
        heat_kernel(asymmetric, t=float("nan"))
    with pytest.raises(ValueError):
        heat_kernel(asymmetric, t=[1.0, 2.0])
    with pytest.raises(ValueError):
        heat_kernel(asymmetric, t="10")
    with pytest.raises(ValueError):
        heat_kernel(np.ones((3, 2)))
    with pytest.raises(ValueError):
        heat_kernel(np.ones((2, 2, 2)))
    with pytest.raises(ValueError):
        heat_kernel(asymmetric, symmetric=False)
    with pytest.raises(ValueError):
        heat_kernel(np.zeros((3, 3)), t=0.0)  # largest eigenvalue must be > 0
    with pytest.raises(ValueError):
        heat_kernel(-np.eye(3))
    with pytest.raises(ValueError):
        heat_kernel(np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_device_is_a_torch_device():
    import torch

    assert isinstance(DEVICE, torch.device)
    assert DEVICE.type in {"cpu", "cuda"}


# ─── .logCPM / .regressLibSize / .kernelEffect ─────────────────────────────

def test_log_cpm_uses_full_matrix_library_size_and_population_sd():
    counts = pd.DataFrame(
        {
            "c1": [10, 0, 5, 1],
            "c2": [20, 4, 0, 2],
            "c3": [30, 0, 5, 3],
        },
        index=["g1", "g2", "g3", "g4"],
    )
    genes = ["g1", "g3"]
    stats = log_cpm(counts, genes)

    full = counts.to_numpy(dtype=np.float64)
    np.testing.assert_allclose(stats["lib_size"], full.sum(axis=0))
    subset = counts.loc[genes].to_numpy(dtype=np.float64)
    expected_L = np.log1p(subset / stats["lib_size"][None, :] * 1e6)
    np.testing.assert_allclose(stats["L"], expected_L, rtol=0, atol=1e-15)
    np.testing.assert_allclose(stats["mu"], expected_L.mean(axis=1), rtol=0, atol=1e-15)
    # population sd: divide by n, not n - 1
    expected_sd = np.sqrt(((expected_L - expected_L.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
    np.testing.assert_allclose(stats["sd"], expected_sd, rtol=1e-12)
    assert list(stats["genes"]) == genes

    # a zero-variance gene gets sd = NaN
    constant = pd.DataFrame(np.ones((2, 4)), index=["a", "b"])
    constant_stats = log_cpm(constant)
    assert np.isnan(constant_stats["sd"]).all()


def test_log_cpm_missing_gene_raises():
    counts = pd.DataFrame(np.ones((2, 3)), index=["g1", "g2"])
    with pytest.raises(ValueError):
        log_cpm(counts, ["g1", "g9"])


def test_regress_lib_size_removes_the_library_size_axis():
    counts = simulate_modules(n_genes=12, n_cells=80)
    stats = log_cpm(counts)
    residuals = regress_lib_size(stats)

    assert residuals.shape == stats["L"].shape
    centred_log_lib = np.log(stats["lib_size"])
    centred_log_lib -= centred_log_lib.mean()
    # OLS residuals are orthogonal to the (centred) regressor
    np.testing.assert_allclose(residuals @ centred_log_lib, 0.0, atol=1e-12)
    # and the gene means are unchanged (intercept in the model)
    np.testing.assert_allclose(residuals.mean(axis=1), 0.0, atol=1e-12)

    # equal library sizes: R returns the centred log1p(CPM) matrix
    equal_depth = pd.DataFrame(np.ones((3, 5)), index=["a", "b", "c"])
    equal_stats = log_cpm(equal_depth)
    np.testing.assert_allclose(
        regress_lib_size(equal_stats),
        equal_stats["L"] - equal_stats["mu"][:, None],
        rtol=0,
        atol=1e-15,
    )


def test_kernel_effect_matches_the_reference_formula():
    counts = simulate_modules(n_genes=8, n_cells=60)
    stats = log_cpm(counts)
    rng = np.random.default_rng(7)
    kernel = rng.normal(size=(8, 8))
    kernel = pd.DataFrame(kernel, index=counts.index, columns=counts.index)

    effect = kernel_effect(kernel, stats, [["g1"], ["g2", "g5"]])
    assert effect.shape == (2, 8)
    expected = np.empty_like(effect)
    for row, ko in enumerate([["g1"], ["g2", "g5"]]):
        positions = [counts.index.get_loc(gene) for gene in ko]
        w = -stats["mu"][positions] / stats["sd"][positions]
        expected[row] = (w @ kernel.to_numpy()[positions, :]) * stats["sd"]
    np.testing.assert_allclose(effect, expected, rtol=0, atol=1e-12)

    # a gene whose sd is NaN contributes nothing (R: w[is.na(w)] <- 0)
    nan_stats = {
        "L": stats["L"].copy(),
        "mu": stats["mu"].copy(),
        "sd": stats["sd"].copy(),
        "lib_size": stats["lib_size"].copy(),
        "genes": list(stats["genes"]),
    }
    nan_stats["sd"] = nan_stats["sd"].astype(float)
    nan_stats["sd"][0] = np.nan
    direct = kernel_effect(kernel, nan_stats, [["g1"]])
    zero = np.zeros_like(direct)
    np.testing.assert_allclose(direct, zero, rtol=0, atol=1e-15)


# ─── knockoutDirection ─────────────────────────────────────────────────────

def test_knockout_direction_same_module_goes_down(module_counts):
    directions = knockout_direction(module_counts, gKO="g1")

    assert directions.shape == (1, N_GENES)
    assert list(directions.columns) == list(module_counts.index)
    same_module = _module_members(module_counts.index, 1, exclude=("g1",))
    assert (directions.loc["g1", same_module] < 0).all()

    # a multi-gene knockout is one row named by the joined genes
    multi = knockout_direction(module_counts, gKO=[["g1", "g4"]])
    assert list(multi.index) == ["g1+g4"]
    assert multi.shape == (1, N_GENES)


def test_knockout_direction_requires_known_genes(module_counts):
    with pytest.raises(ValueError):
        knockout_direction(module_counts, gKO="not_a_gene")


def test_knockout_direction_depth_regression():
    counts = simulate_modules()
    rng = np.random.default_rng(2)
    depth = np.exp(rng.normal(0.0, 0.8, size=counts.shape[1]))
    rate = 0.3 * (counts.to_numpy() + 0.5) * depth[None, :]
    values = rng.poisson(rate.ravel(order="F"))
    depth_counts = pd.DataFrame(
        values.reshape(counts.shape, order="F"),
        index=counts.index,
        columns=counts.columns,
    )

    same_module = _module_members(counts.index, 1, exclude=("g1",))
    other_genes = _module_members(counts.index, 2) + _module_members(counts.index, 3)

    # without the regression the depth axis dominates: every gene goes down
    plain = knockout_direction(depth_counts, gKO="g1")
    assert (plain.loc["g1", [g for g in counts.index if g != "g1"]] < 0).all()

    # with it only the knocked-out gene's module goes down
    corrected = knockout_direction(
        depth_counts, gKO="g1", regress_lib_size=True
    )
    assert (corrected.loc["g1", same_module] < 0).all()
    assert np.mean(corrected.loc["g1", other_genes].to_numpy() > 0) > 0.8


# ─── hkManifoldAlignment ───────────────────────────────────────────────────

def test_hk_manifold_alignment_distances(module_counts, module_network):
    distances = hk_manifold_alignment(
        module_network, module_counts, gKO=["g1"], t=10.0
    )

    assert distances.shape == (1, N_GENES)
    assert list(distances.index) == ["g1"]
    assert list(distances.columns) == list(module_counts.index)
    assert np.all(np.isfinite(distances.to_numpy()))
    assert (distances.to_numpy() >= 0).all()

    # the knocked-out gene loses its mean log1p(CPM) expression
    assert distances.loc["g1", "g1"] == pytest.approx(
        _mean_log1p_cpm(module_counts, "g1"), rel=0, abs=1e-12
    )

    # multi-gene knockouts: one row per set, each gene entry is its own mean
    multi = hk_manifold_alignment(
        module_network, module_counts, gKO=[["g1", "g4"]], t=10.0
    )
    assert list(multi.index) == ["g1+g4"]
    assert multi.loc["g1+g4", "g1"] == pytest.approx(
        _mean_log1p_cpm(module_counts, "g1"), rel=0, abs=1e-12
    )
    assert multi.loc["g1+g4", "g4"] == pytest.approx(
        _mean_log1p_cpm(module_counts, "g4"), rel=0, abs=1e-12
    )

    # gKO=None knocks out every network gene separately
    everything = hk_manifold_alignment(module_network, module_counts, t=10.0)
    assert everything.shape == (N_GENES, N_GENES)
    assert list(everything.index) == list(module_counts.index)


def test_hk_manifold_alignment_reuses_precomputed_kernel(
    module_counts, module_network
):
    network_free = module_network.to_numpy().copy()
    np.fill_diagonal(network_free, 0.0)
    kernel = heat_kernel(network_free, t=10.0)

    expected = hk_manifold_alignment(
        module_network, module_counts, gKO=["g1", "g5"], t=10.0
    )
    reused = hk_manifold_alignment(
        module_network,
        module_counts,
        gKO=["g1", "g5"],
        t=10.0,
        H=kernel,
    )
    np.testing.assert_allclose(
        reused.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12
    )
    # a DataFrame kernel (with names) works as well
    named_kernel = pd.DataFrame(
        kernel, index=module_network.index, columns=module_network.columns
    )
    named = hk_manifold_alignment(
        module_network, module_counts, gKO=["g1", "g5"], t=10.0, H=named_kernel
    )
    np.testing.assert_allclose(
        named.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12
    )


def test_hk_manifold_alignment_accepts_plain_arrays(
    module_counts, module_network
):
    from_frame = hk_manifold_alignment(
        module_network, module_counts, gKO=["g1"], t=10.0
    )
    from_arrays = hk_manifold_alignment(
        module_network.to_numpy(),
        module_counts,
        gKO=["g1"],
        t=10.0,
        gene_names=list(module_counts.index),
    )
    np.testing.assert_allclose(
        from_arrays.to_numpy(), from_frame.to_numpy(), rtol=0, atol=1e-12
    )
    # unknown knockout genes are rejected
    with pytest.raises(ValueError):
        hk_manifold_alignment(module_network, module_counts, gKO=["g99"])


# ─── R parity (skipped when Rscript / the 2.0 sources are unavailable) ─────

R_PARITY_SKIP = pytest.mark.skipif(
    RSCRIPT is None or not R_SOURCE.exists(),
    reason="Rscript or scTenifoldKnk 2.0 R/heatKernel.R source not available",
)


def _read_r_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    return frame


@R_PARITY_SKIP
def test_r_parity(tmp_path):
    rng = np.random.default_rng(42)
    n_genes, n_cells = 20, 120
    genes = [f"g{i}" for i in range(1, n_genes + 1)]
    cells = [f"c{i}" for i in range(1, n_cells + 1)]

    modules = rng.gamma(shape=2.0, scale=1.0, size=(3, n_cells))
    loadings = np.zeros((n_genes, 3))
    loadings[np.arange(n_genes), np.arange(n_genes) % 3] = rng.uniform(
        0.5, 2.0, size=n_genes
    )
    counts = pd.DataFrame(
        rng.poisson(5.0 * (loadings @ modules)), index=genes, columns=cells
    )
    network = pd.DataFrame(
        rng.normal(size=(n_genes, n_genes)) * 0.5, index=genes, columns=genes
    )
    names = list("abcdef")
    matrix = pd.DataFrame(
        rng.normal(size=(6, 6)), index=names, columns=names
    )

    counts.to_csv(tmp_path / "counts.csv", float_format="%.17g")
    network.to_csv(tmp_path / "WT.csv", float_format="%.17g")
    matrix.to_csv(tmp_path / "A.csv", float_format="%.17g")

    # Python results
    expected_kernel = pd.DataFrame(
        heat_kernel(matrix, t=3.0), index=names, columns=names
    )
    expected_distances = hk_manifold_alignment(
        network, counts, gKO=[["g1"], ["g2", "g4"]], t=10.0
    )
    expected_direction = knockout_direction(counts, gKO="g1", t=5.0)
    expected_regressed = knockout_direction(
        counts, gKO="g1", t=5.0, regress_lib_size=True
    )

    r_source = str(R_SOURCE).replace("\\", "/")
    script = tmp_path / "parity.R"
    script.write_text(
        f"""options(digits = 17)
source('{r_source}')
A <- as.matrix(read.csv('A.csv', row.names = 1, check.names = FALSE))
WT <- as.matrix(read.csv('WT.csv', row.names = 1, check.names = FALSE))
X <- as.matrix(read.csv('counts.csv', row.names = 1, check.names = FALSE))
write.csv(heatKernel(A, t = 3), 'H_R.csv')
write.csv(hkManifoldAlignment(WT, X, gKO = list('g1', c('g2', 'g4')), t = 10), 'D_R.csv')
write.csv(knockoutDirection(X, gKO = 'g1', t = 5), 'dir_R.csv')
write.csv(knockoutDirection(X, gKO = 'g1', t = 5, regressLibSize = TRUE), 'dirReg_R.csv')
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [RSCRIPT, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        pytest.fail(
            f"Rscript failed (exit {result.returncode}):\n{result.stderr}"
        )

    for python_value, r_file in (
        (expected_kernel, "H_R.csv"),
        (expected_distances, "D_R.csv"),
        (expected_direction, "dir_R.csv"),
        (expected_regressed, "dirReg_R.csv"),
    ):
        r_value = _read_r_csv(tmp_path / r_file)
        assert list(r_value.index) == list(python_value.index)
        assert list(r_value.columns) == list(python_value.columns)
        np.testing.assert_allclose(
            python_value.to_numpy(),
            r_value.loc[python_value.index, python_value.columns].to_numpy(),
            rtol=0,
            atol=1e-8,
        )
