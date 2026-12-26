"""GPU parity tests for the correlation kernel behind ``knockout_direction``.

``knockout_direction`` forms the gene-gene Pearson correlation matrix of
log1p(CPM) expression.  It is computed with torch in ``float64`` on
:data:`virt_knock.heat.DEVICE` (CUDA when available), falling back to
``np.corrcoef``.  These tests check that

* the GPU kernel matches the numpy reference (including zero-variance genes),
* ``knockout_direction`` as a whole is unchanged (several sizes, multi-gene
  knockouts, ``regress_lib_size=True``),
* gene blocking does not change the result,
* the result still matches R's ``knockoutDirection``.

Everything is skipped on CPU-only machines (or when ``VIRT_KNOCK_DEVICE=cpu``).
"""
from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from virt_knock import heat
from virt_knock.heat import knockout_direction, log_cpm

# ─── Skip conditions ───────────────────────────────────────────────────────

GPU_AVAILABLE = heat._correlation_device() is not None
GPU_ONLY = pytest.mark.skipif(
    not GPU_AVAILABLE, reason="CUDA device with float64 support required"
)

REPO_ROOT = Path(__file__).resolve().parents[1]
# _recon/scTenifoldKnk/R/heatKernel.R relative to the repository root
R_SOURCE = REPO_ROOT.parent / "_recon" / "scTenifoldKnk" / "R" / "heatKernel.R"
RSCRIPT = shutil.which("Rscript")


def _rscript_works() -> bool:
    """True when ``Rscript`` can actually run (some DLL setups break it)."""
    if RSCRIPT is None or not R_SOURCE.exists():
        return False
    try:
        probe = subprocess.run(
            [RSCRIPT, "-e", "cat('ok')"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0 and "ok" in probe.stdout


R_PARITY_SKIP = pytest.mark.skipif(
    not _rscript_works(),
    reason="Rscript or scTenifoldKnk 2.0 R/heatKernel.R source not available "
    "(or Rscript cannot run in this environment)",
)


# ─── Helpers (same count generator as tests/test_heat.py) ──────────────────

def simulate_counts(
    n_genes: int = 60, n_cells: int = 300, seed: int = 1
) -> pd.DataFrame:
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


def with_zero_variance_gene(counts: pd.DataFrame) -> pd.DataFrame:
    """Append an all-zero gene: log1p(CPM) is constant, so its sd is 0."""
    counts = counts.copy()
    counts.loc["gconst"] = 0
    return counts


def _numpy_direction(
    monkeypatch, counts: pd.DataFrame, **kwargs
) -> pd.DataFrame:
    """Run ``knockout_direction`` with the numpy/CPU reference path."""
    import torch

    with monkeypatch.context() as patch:
        patch.setattr(heat, "_correlation_device", lambda: None)
        patch.setattr(heat, "DEVICE", torch.device("cpu"))
        return knockout_direction(counts, **kwargs)


def _numpy_correlation(monkeypatch, matrix: np.ndarray) -> np.ndarray:
    """Run ``heat._pearson_correlation`` forced onto the numpy path."""
    with monkeypatch.context() as patch, warnings.catch_warnings():
        # np.corrcoef warns about zero degrees of freedom for the 1-cell case
        warnings.simplefilter("ignore", RuntimeWarning)
        patch.setattr(heat, "_correlation_device", lambda: None)
        return heat._pearson_correlation(matrix)


# ─── Correlation kernel: GPU vs numpy ─────────────────────────────────────

@GPU_ONLY
@pytest.mark.parametrize(
    "n_genes,n_cells,seed", [(20, 40, 1), (60, 300, 2), (131, 257, 3)]
)
def test_gpu_correlation_matches_numpy(n_genes, n_cells, seed):
    counts = simulate_counts(n_genes, n_cells, seed)
    expression = log_cpm(counts)["L"]

    reference = heat._pearson_correlation_numpy(expression)
    gpu = heat._pearson_correlation_gpu(expression, block_genes=17)
    assert gpu.dtype == np.float64
    assert gpu.shape == reference.shape
    np.testing.assert_allclose(gpu, reference, rtol=0, atol=1e-12)


@GPU_ONLY
def test_gpu_correlation_zero_variance_gene_is_zero():
    counts = with_zero_variance_gene(simulate_counts(25, 120, 7))
    expression = log_cpm(counts)["L"]

    reference = heat._pearson_correlation_numpy(expression)
    gpu = heat._pearson_correlation_gpu(expression)
    np.testing.assert_allclose(gpu, reference, rtol=0, atol=1e-12)
    # the all-zero gene has no defined correlation: row and column are zero
    assert np.all(gpu[-1] == 0.0)
    assert np.all(gpu[:, -1] == 0.0)

    # same for a constant (non-zero) expression row
    constant = np.vstack([expression, np.full((1, expression.shape[1]), 2.5)])
    np.testing.assert_allclose(
        heat._pearson_correlation_gpu(constant, block_genes=6),
        heat._pearson_correlation_numpy(constant),
        rtol=0,
        atol=1e-12,
    )


@GPU_ONLY
def test_gpu_correlation_edge_cases(monkeypatch):
    # no genes: empty matrix
    empty = np.zeros((0, 5), dtype=np.float64)
    assert heat._pearson_correlation(empty).shape == (0, 0)
    np.testing.assert_array_equal(
        heat._pearson_correlation(empty), _numpy_correlation(monkeypatch, empty)
    )

    # a single cell: R's cor() has no observations -> all NA -> 0
    single_cell = np.arange(5, dtype=np.float64).reshape(5, 1)
    expected_single = _numpy_correlation(monkeypatch, single_cell)
    np.testing.assert_array_equal(
        heat._pearson_correlation(single_cell), expected_single
    )
    assert np.all(expected_single == 0.0)

    # one gene: the correlation with itself is exactly 1
    one_gene = np.arange(5, dtype=np.float64).reshape(1, 5)
    np.testing.assert_allclose(
        heat._pearson_correlation(one_gene), [[1.0]], rtol=0, atol=1e-15
    )


# ─── knockout_direction: GPU vs numpy ─────────────────────────────────────

@GPU_ONLY
@pytest.mark.parametrize("n_genes,n_cells,seed", [(20, 64, 11), (60, 180, 12)])
def test_gpu_knockout_direction_matches_numpy(monkeypatch, n_genes, n_cells, seed):
    counts = with_zero_variance_gene(simulate_counts(n_genes, n_cells, seed))

    gpu = knockout_direction(counts, gKO="g1", t=5.0)
    numpy = _numpy_direction(monkeypatch, counts, gKO="g1", t=5.0)

    assert list(gpu.index) == list(numpy.index) == ["g1"]
    assert list(gpu.columns) == list(numpy.columns) == list(counts.index)
    assert np.all(np.isfinite(gpu.to_numpy()))
    np.testing.assert_allclose(
        gpu.to_numpy(), numpy.to_numpy(), rtol=0, atol=1e-10
    )


@GPU_ONLY
def test_gpu_knockout_direction_multi_gene_and_regression(monkeypatch):
    counts = with_zero_variance_gene(simulate_counts(60, 300, 13))

    # one multi-gene knockout (including the zero-variance gene) ...
    gpu_multi = knockout_direction(counts, gKO=[["g1", "g4", "gconst"]], t=5.0)
    numpy_multi = _numpy_direction(
        monkeypatch, counts, gKO=[["g1", "g4", "gconst"]], t=5.0
    )
    assert list(gpu_multi.index) == ["g1+g4+gconst"]
    np.testing.assert_allclose(
        gpu_multi.to_numpy(), numpy_multi.to_numpy(), rtol=0, atol=1e-10
    )

    # ... and the library-size regression variant
    gpu_regressed = knockout_direction(
        counts, gKO=["g1", "g2"], t=5.0, regress_lib_size=True
    )
    numpy_regressed = _numpy_direction(
        monkeypatch, counts, gKO=["g1", "g2"], t=5.0, regress_lib_size=True
    )
    assert list(gpu_regressed.index) == ["g1", "g2"]
    np.testing.assert_allclose(
        gpu_regressed.to_numpy(), numpy_regressed.to_numpy(), rtol=0, atol=1e-10
    )


# ─── Gene blocking / memory sanity ────────────────────────────────────────

@GPU_ONLY
def test_gene_blocking_is_exact(monkeypatch):
    counts = with_zero_variance_gene(simulate_counts(70, 150, 14))
    expected = knockout_direction(counts, gKO=["g2"], t=5.0)

    # 7-gene blocks (and 1-gene blocks at the kernel level) change nothing
    with monkeypatch.context() as patch:
        patch.setattr(heat, "_GPU_CORR_BLOCK_GENES", 7)
        chunked = knockout_direction(counts, gKO=["g2"], t=5.0)
    np.testing.assert_allclose(
        chunked.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12
    )

    expression = log_cpm(counts)["L"]
    reference = heat._pearson_correlation_numpy(expression)
    np.testing.assert_allclose(
        heat._pearson_correlation_gpu(expression, block_genes=1),
        reference,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        heat._pearson_correlation_gpu(expression, block_genes=len(expression)),
        reference,
        rtol=0,
        atol=1e-12,
    )


# ─── R parity (skipped without Rscript / the 2.0 sources) ─────────────────

@GPU_ONLY
@R_PARITY_SKIP
def test_gpu_knockout_direction_matches_r(tmp_path):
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
    counts.loc["g10"] = 0  # all-zero gene: R gives NA correlations -> 0

    counts.to_csv(tmp_path / "counts.csv", float_format="%.17g")

    expected_direction = knockout_direction(counts, gKO="g1", t=5.0)
    expected_regressed = knockout_direction(
        counts, gKO="g1", t=5.0, regress_lib_size=True
    )

    r_source = str(R_SOURCE).replace("\\", "/")
    script = tmp_path / "parity.R"
    script.write_text(
        f"""options(digits = 17)
source('{r_source}')
X <- as.matrix(read.csv('counts.csv', row.names = 1, check.names = FALSE))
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
        pytest.fail(f"Rscript failed (exit {result.returncode}):\n{result.stderr}")

    for python_value, r_file in (
        (expected_direction, "dir_R.csv"),
        (expected_regressed, "dirReg_R.csv"),
    ):
        r_value = pd.read_csv(tmp_path / r_file, index_col=0)
        r_value.index = r_value.index.astype(str)
        r_value.columns = r_value.columns.astype(str)
        assert list(r_value.index) == list(python_value.index)
        assert list(r_value.columns) == list(python_value.columns)
        np.testing.assert_allclose(
            python_value.to_numpy(),
            r_value.loc[python_value.index, python_value.columns].to_numpy(),
            rtol=0,
            atol=1e-8,
        )


@GPU_ONLY
def test_heat_kernel_tensor_matches_numpy():
    from virt_knock.heat import heat_kernel

    rng = np.random.default_rng(11)
    n = 80
    a = rng.normal(size=(n, n))
    a = (a + a.T) / 2.0
    numpy_kernel = heat_kernel(a, t=4.0)
    tensor_kernel = heat_kernel(a, t=4.0, return_tensor=True)
    assert tensor_kernel.device.type == "cuda"
    np.testing.assert_allclose(tensor_kernel.detach().cpu().numpy(),
                               numpy_kernel, atol=1e-12)


@GPU_ONLY
def test_hk_device_tensor_matches_dataframe_and_kernel_effect():
    from virt_knock.heat import (heat_kernel, hk_manifold_alignment,
                                 kernel_effect)

    rng = np.random.default_rng(12)
    n_genes, n_cells = 60, 50
    counts = pd.DataFrame(
        rng.poisson(5.0, size=(n_genes, n_cells)),
        index=[f"g{i}" for i in range(n_genes)],
        columns=[f"c{i}" for i in range(n_cells)],
    )
    a = rng.normal(size=(n_genes, n_genes))
    wt = pd.DataFrame((a + a.T) / 2.0, index=counts.index,
                      columns=counts.index)
    ko = [["g0"], ["g1", "g3"], ["g5"]]

    numpy_kernel = heat_kernel(wt, t=10.0)
    tensor_kernel = heat_kernel(wt, t=10.0, return_tensor=True)
    dataframe_dist = hk_manifold_alignment(wt, counts, gKO=ko, t=10.0,
                                           H=numpy_kernel)
    tensor_dist = hk_manifold_alignment(wt, counts, gKO=ko, t=10.0,
                                        H=tensor_kernel, return_tensor=True)
    assert tensor_dist.device.type == "cuda"
    np.testing.assert_allclose(tensor_dist.detach().cpu().numpy(),
                               dataframe_dist.to_numpy(), atol=1e-12)

    stats = log_cpm(counts)
    from_numpy = kernel_effect(numpy_kernel, stats, ko)
    from_tensor = kernel_effect(tensor_kernel, stats, ko, return_tensor=True)
    np.testing.assert_allclose(from_tensor.detach().cpu().numpy(),
                               from_numpy, atol=1e-12)
