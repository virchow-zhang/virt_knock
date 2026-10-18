"""Tests for the exact PC-network builder in ``virt_knock.pcnet``.

The Python implementation is a line-for-line port of scTenifoldNet 1.4.3's
``pcNet`` (``_recon/scTenifoldNet/R/pcNet.R``).  It is verified three ways:

1. against a self-contained naive reference: one economy SVD per gene,
   projecting the target gene onto the leading principal components of the
   other genes (no R needed);
2. against R 1.4.3 itself, sourcing ``R/pcNet.R`` (skipped when Rscript or
   the sources are unavailable), covering both ``n_cells <= n_genes`` and
   ``n_cells > n_genes``, scaling, quantile filtering, symmetrisation and
   constant genes;
3. optionally against the installed ``scTenifoldNet`` 1.3 ``pcNet``, which
   computes the same coefficients with one ``RSpectra::svds`` per gene.

The contract under test: row ``k`` of the returned network holds the PCR
coefficients of gene ``k`` regressed on all other genes (columns = regulator
genes), the diagonal is zero, and constant genes have zero rows and columns.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from virt_knock.pcnet import pc_network_exact

# _recon/scTenifoldNet/R/pcNet.R relative to the repository root
REPO_ROOT = Path(__file__).resolve().parents[1]
R_SOURCE = REPO_ROOT.parent / "_recon" / "scTenifoldNet" / "R" / "pcNet.R"
RSCRIPT = shutil.which("Rscript")


# ─── Helpers ────────────────────────────────────────────────────────────────

def simulate_counts(n_genes: int, n_cells: int, seed: int = 1) -> np.ndarray:
    """Poisson counts (genes x cells) with a reproducible seed."""
    rng = np.random.default_rng(seed)
    return rng.poisson(5.0, size=(n_genes, n_cells)).astype(np.float64)


def naive_pc_network(x: np.ndarray, n_comp: int = 3) -> np.ndarray:
    """Naive exact definition: one economy SVD per gene.

    For gene ``k``, with ``y`` its standardized expression and ``A`` the
    standardized expression of every other gene (cells x genes-1):

        beta = V diag(1 / s) U' y,      A = U diag(s) V'

    Row ``k`` of the result holds ``beta`` (the diagonal stays zero).  Constant
    genes cannot be standardized; they are dropped before the regressions and
    re-added as empty rows/columns, exactly like ``pcNet``.
    """
    x = np.asarray(x, dtype=np.float64)
    n_genes, n_cells = x.shape

    # Constant genes: all values equal to the first one.
    non_constant = np.any(x != x[:, :1], axis=1)
    keep = np.flatnonzero(non_constant)
    network = np.zeros((n_genes, n_genes), dtype=np.float64)
    if keep.size == 0:
        return network

    sub = x[keep]
    centered = sub - sub.mean(axis=1, keepdims=True)
    x_std = centered / np.sqrt(
        np.sum(centered * centered, axis=1, keepdims=True) / max(1, n_cells - 1)
    )

    sub_network = np.zeros((keep.size, keep.size), dtype=np.float64)
    for k in range(keep.size):
        mask = np.arange(keep.size) != k
        a = x_std[mask].T                       # cells x (genes - 1)
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        u, s, v = u[:, :n_comp], s[:n_comp], vt[:n_comp].T
        sub_network[k, mask] = v @ ((u.T @ x_std[k]) / s)
    network[np.ix_(keep, keep)] = sub_network
    return network


def _write_bin(path: Path, array: np.ndarray) -> None:
    """Write a float64 array row-major (read back by R with byrow = TRUE)."""
    path.write_bytes(np.ascontiguousarray(array, dtype=np.float64).tobytes())


def _read_bin(path: Path, shape) -> np.ndarray:
    """Read a row-major float64 array written by the R helper below."""
    return np.frombuffer(path.read_bytes(), dtype=np.float64).reshape(shape)


# ─── Naive exact reference (no R needed) ────────────────────────────────────

@pytest.mark.parametrize(
    "n_genes, n_cells",
    [
        (10, 25),   # more cells than genes: genes x genes Gram
        (40, 12),   # fewer cells than genes: cells x cells Gram
        (9, 14),    # constant gene added below
        (25, 25),   # square
        (12, 7),    # n_cells - 1 > n_comp: still full rank after centering
    ],
)
def test_matches_naive_per_gene_svd(n_genes, n_cells):
    x = simulate_counts(n_genes, n_cells, seed=n_genes * 100 + n_cells)
    if (n_genes, n_cells) == (9, 14):
        x[2] = 7.0  # constant gene: must not disturb the other genes

    net = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    reference = naive_pc_network(x, n_comp=3)

    assert net.shape == (n_genes, n_genes)
    np.testing.assert_array_equal(np.diag(net), 0.0)
    np.testing.assert_allclose(net, reference, rtol=0, atol=1e-9)


def test_dataframe_input_matches_ndarray():
    x = simulate_counts(12, 30, seed=3)
    genes = [f"g{i}" for i in range(1, 13)]
    frame = pd.DataFrame(x, index=genes, columns=[f"c{i}" for i in range(1, 31)])

    from_array = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    from_frame = pc_network_exact(frame, n_comp=3, q=0.0, scale_scores=False)
    with_names = pc_network_exact(
        x, n_comp=3, q=0.0, scale_scores=False, gene_names=genes
    )
    np.testing.assert_array_equal(from_frame, from_array)
    np.testing.assert_array_equal(with_names, from_array)


# ─── Constant genes ────────────────────────────────────────────────────────

def test_constant_genes_get_no_edges():
    x = simulate_counts(9, 14, seed=5)
    x[2] = 7.0      # constant non-zero gene
    x[6] = 0.0      # all-zero gene

    net = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    assert net.shape == (9, 9)
    for gene in (2, 6):
        np.testing.assert_array_equal(net[gene], 0.0)
        np.testing.assert_array_equal(net[:, gene], 0.0)

    # The network among the remaining genes is the same as if the constant
    # genes had been removed from x beforehand.
    keep = np.array([True, True, False, True, True, True, False, True, True])
    sub = pc_network_exact(x[keep], n_comp=3, q=0.0, scale_scores=False)
    np.testing.assert_allclose(net[np.ix_(keep, keep)], sub, rtol=0, atol=1e-12)


def test_subsample_with_zero_gene_returns_full_matrix():
    """A random subsample that leaves an all-zero gene still returns the full
    gene set (the zero gene as an empty row/column)."""
    x = simulate_counts(30, 40, seed=13)
    x[5] = 0.0
    rng = np.random.default_rng(0)
    cells = rng.choice(x.shape[1], 20, replace=False)
    sub = x[:, cells]
    assert not np.any(sub[5] != 0)  # still constant after subsampling

    net = pc_network_exact(sub, n_comp=3, q=0.0)
    assert net.shape == (30, 30)
    assert np.any(net != 0)
    assert np.all(np.isfinite(net))
    np.testing.assert_array_equal(net[5], 0.0)
    np.testing.assert_array_equal(net[:, 5], 0.0)
    np.testing.assert_array_equal(np.diag(net), 0.0)


# ─── Post-processing ───────────────────────────────────────────────────────

def test_scale_scores_and_quantile_filter():
    x = simulate_counts(12, 20, seed=9)
    raw = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    scaled = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=True)

    # scaleScores divides by the largest absolute value
    np.testing.assert_allclose(
        scaled, raw / np.max(np.abs(raw)), rtol=0, atol=1e-15
    )
    assert np.max(np.abs(scaled)) == pytest.approx(1.0)

    # Filtering is applied *after* scaling, with the R type-7 quantile and a
    # strict "<" comparison (edges equal to the threshold survive).
    q = 0.9
    filtered = pc_network_exact(x, n_comp=3, q=q, scale_scores=True)
    threshold = np.quantile(np.abs(scaled), q)
    expected = np.where(np.abs(scaled) < threshold, 0.0, scaled)
    np.testing.assert_array_equal(filtered, expected)
    assert np.max(np.abs(filtered)) == pytest.approx(1.0)
    # The unfiltered largest entry survives, everything sub-threshold is gone.
    assert np.count_nonzero(filtered) < np.count_nonzero(scaled)


def test_q_zero_and_q_one_disable_filtering():
    x = simulate_counts(10, 18, seed=21)
    unfiltered = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    no_filter = pc_network_exact(x, n_comp=3, q=1.0, scale_scores=False)
    np.testing.assert_array_equal(no_filter, unfiltered)


def test_symmetric_averaging():
    x = simulate_counts(14, 22, seed=17)
    raw = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False)
    sym = pc_network_exact(x, n_comp=3, q=0.0, scale_scores=False, symmetric=True)

    np.testing.assert_allclose(sym, (raw + raw.T) / 2.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(sym, sym.T, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(np.diag(sym), 0.0)


def test_full_matrix_finiteness_and_filtering_smoke():
    """Larger matrix: full gene set returned, diagonal zero, sparse after q."""
    x = simulate_counts(120, 40, seed=23)
    net = pc_network_exact(x, n_comp=3, q=0.95)
    assert net.shape == (120, 120)
    assert np.all(np.isfinite(net))
    np.testing.assert_array_equal(np.diag(net), 0.0)
    assert np.max(np.abs(net)) == pytest.approx(1.0)
    assert np.mean(net == 0) > 0.9


# ─── Input validation ─────────────────────────────────────────────────────

def test_invalid_arguments():
    x = simulate_counts(10, 20, seed=1)

    with pytest.raises(ValueError, match="n_comp must be >= 2"):
        pc_network_exact(x, n_comp=1)

    with pytest.raises(ValueError, match="number of non-constant genes"):
        pc_network_exact(x[:5], n_comp=5)

    with pytest.raises(ValueError, match="number of non-constant genes"):
        pc_network_exact(np.full((4, 10), 3.0), n_comp=2)

    with pytest.raises(ValueError, match="q must be in"):
        pc_network_exact(x, q=-0.1)
    with pytest.raises(ValueError, match="q must be in"):
        pc_network_exact(x, q=1.5)

    with pytest.raises(ValueError, match="2-D"):
        pc_network_exact(np.arange(5.0), n_comp=2)

    with pytest.raises(ValueError, match="gene_names"):
        pc_network_exact(x, n_comp=2, gene_names=["g1", "g2"])

    with pytest.raises(ValueError, match="at least one cell"):
        pc_network_exact(np.zeros((5, 0)), n_comp=2)


# ─── R parity (skipped when Rscript / the 1.4.3 sources are unavailable) ────

_R_SCRIPT = r"""
options(digits = 17, warn = 1)
source('__R_SOURCE__')

read_dbl <- function(f, nr, nc) {
  matrix(readBin(f, 'double', n = nr * nc), nrow = nr, ncol = nc, byrow = TRUE)
}
write_dbl <- function(m, f) {
  con <- file(f, 'wb')
  writeBin(as.double(t(as.matrix(m))), con)
  close(con)
}

X1 <- read_dbl('X1.bin', 10, 25)
write_dbl(pcNet(X1, nComp = 3, scaleScores = TRUE,  symmetric = FALSE, q = 0,
                verbose = FALSE, nCores = 1), 'X1_scale.bin')
write_dbl(pcNet(X1, nComp = 3, scaleScores = TRUE,  symmetric = FALSE, q = 0.9,
                verbose = FALSE, nCores = 1), 'X1_q09.bin')
write_dbl(pcNet(X1, nComp = 3, scaleScores = TRUE,  symmetric = TRUE,  q = 0,
                verbose = FALSE, nCores = 1), 'X1_sym.bin')
write_dbl(pcNet(X1, nComp = 3, scaleScores = FALSE, symmetric = FALSE, q = 0,
                verbose = FALSE, nCores = 1), 'X1_raw.bin')

X2 <- read_dbl('X2.bin', 40, 12)
write_dbl(pcNet(X2, nComp = 3, scaleScores = TRUE, symmetric = FALSE, q = 0,
                verbose = FALSE, nCores = 1), 'X2_scale.bin')

X3 <- read_dbl('X3.bin', 9, 14)
write_dbl(pcNet(X3, nComp = 3, scaleScores = TRUE, symmetric = FALSE, q = 0,
                verbose = FALSE, nCores = 1), 'X3_scale.bin')

X4 <- read_dbl('X4.bin', 6, 3)
write_dbl(pcNet(X4, nComp = 3, scaleScores = FALSE, symmetric = FALSE, q = 0,
                verbose = FALSE, nCores = 1), 'X4_raw.bin')

# Optional: installed scTenifoldNet 1.3 pcNet (exact svds per gene).
tryCatch({
  suppressMessages(library(scTenifoldNet))
  write_dbl(scTenifoldNet::pcNet(X1, nComp = 3, scaleScores = TRUE,
                                 symmetric = FALSE, q = 0, verbose = FALSE,
                                 nCores = 1), 'X1_v13.bin')
  cat('scTenifoldNet 1.3 available\n')
}, error = function(e) cat('scTenifoldNet 1.3 unavailable:', conditionMessage(e), '\n'))
"""


@pytest.fixture(scope="module")
def r_parity(tmp_path_factory):
    """Run R 1.4.3 pcNet once over all parity cases; return inputs and outputs."""
    if RSCRIPT is None:
        pytest.skip("Rscript not available")
    if not R_SOURCE.exists():
        pytest.skip(f"scTenifoldNet 1.4.3 source not found: {R_SOURCE}")

    workdir = tmp_path_factory.mktemp("pcnet_r_parity")
    inputs = {
        "X1": simulate_counts(10, 25, seed=7),
        "X2": simulate_counts(40, 12, seed=11),
        "X3": simulate_counts(9, 14, seed=5),
        "X4": simulate_counts(6, 3, seed=2),
    }
    inputs["X3"][2] = 7.0  # constant gene
    for name, matrix in inputs.items():
        _write_bin(workdir / f"{name}.bin", matrix)

    script = workdir / "parity.R"
    script.write_text(
        _R_SCRIPT.replace("__R_SOURCE__", str(R_SOURCE).replace("\\", "/")),
        encoding="utf-8",
    )
    result = subprocess.run(
        [RSCRIPT, str(script)],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        pytest.fail(f"Rscript failed (exit {result.returncode}):\n{result.stderr}")

    outputs = {}
    for path in workdir.glob("*.bin"):
        name = path.stem
        if name.startswith("X") and name[1:].isdigit():
            continue  # input matrices
        side = int(round(np.sqrt(path.stat().st_size // 8)))
        outputs[name] = _read_bin(path, (side, side))
    return inputs, outputs


def _r_case(r_parity, name, matrix, **kwargs):
    inputs, outputs = r_parity
    assert name in outputs, f"R did not produce {name}.bin"
    expected = outputs[name]
    actual = pc_network_exact(inputs[matrix], **kwargs)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)


def test_r_parity_scaled(r_parity):
    _r_case(r_parity, "X1_scale", "X1", n_comp=3, q=0.0, scale_scores=True)


def test_r_parity_raw_coefficients(r_parity):
    _r_case(r_parity, "X1_raw", "X1", n_comp=3, q=0.0, scale_scores=False)


def test_r_parity_quantile_filter(r_parity):
    _r_case(r_parity, "X1_q09", "X1", n_comp=3, q=0.9, scale_scores=True)


def test_r_parity_symmetric(r_parity):
    _r_case(
        r_parity, "X1_sym", "X1",
        n_comp=3, q=0.0, scale_scores=True, symmetric=True,
    )


def test_r_parity_more_genes_than_cells(r_parity):
    _r_case(r_parity, "X2_scale", "X2", n_comp=3, q=0.0, scale_scores=True)


def test_r_parity_constant_gene(r_parity):
    inputs, outputs = r_parity
    expected = outputs["X3_scale"]
    actual = pc_network_exact(inputs["X3"], n_comp=3, q=0.0, scale_scores=True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(actual[2], 0.0)
    np.testing.assert_array_equal(actual[:, 2], 0.0)


def test_r_parity_padded_secular_solve(r_parity):
    """n_cells < n_comp + 1: d/Z padding path of .pcNetSecularWeights."""
    _r_case(r_parity, "X4_raw", "X4", n_comp=3, q=0.0, scale_scores=False)


def test_r_parity_sctenifoldnet_1_3(r_parity):
    """Optional: installed scTenifoldNet 1.3 uses exact per-gene svds."""
    inputs, outputs = r_parity
    if "X1_v13" not in outputs:
        pytest.skip("installed scTenifoldNet 1.3 pcNet output not produced")
    actual = pc_network_exact(inputs["X1"], n_comp=3, q=0.0, scale_scores=True)
    np.testing.assert_allclose(actual, outputs["X1_v13"], rtol=0, atol=1e-6)
