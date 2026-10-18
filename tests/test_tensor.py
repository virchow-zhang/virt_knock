"""Tests for the CP tensor decomposition in ``virt_knock.tensor``.

The reference semantics are scTenifoldNet's ``tensorDecomposition()`` /
rTensor's ``cpDecomposition()`` (K = 3, max_iter = 1000, tol = 1e-5,
nDecimal = 3) as used by scTenifoldKnk 2.0.  rTensor is not installed here,
so the checks are (a) exact recovery of a synthetic low-rank tensor,
(b) an independent comparison against ``tensorly.decomposition.parafac``,
and (c) the API contract (names, rounding, attrs, validation, determinism).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from virt_knock.tensor import tensor_decompose_cp


# ─── Helpers ────────────────────────────────────────────────────────────────

def make_rank_r_tensor(
    g: int = 12, n: int = 4, k: int = 3, seed: int = 0
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return an exact rank-``k`` tensor ``T[i, j, t]`` and its network slices."""
    rng = np.random.default_rng(seed)
    a0 = rng.normal(size=(g, k))
    b0 = rng.normal(size=(g, k))
    c0 = rng.normal(size=(n, k))
    tensor = np.einsum("ir,jr,tr->ijt", a0, b0, c0)
    networks = [tensor[:, :, t].copy() for t in range(n)]
    return tensor, networks


def reference_average(tensor: np.ndarray, n_decimal: int | None = None) -> np.ndarray:
    """R's ``tensorDecomposition`` output for a tensor of reconstructions."""
    average = tensor.mean(axis=-1)
    max_abs = np.max(np.abs(average))
    if max_abs > 0:
        average = average / max_abs
    if n_decimal is not None:
        average = np.round(average, n_decimal)
    return average


def _valid_networks() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.normal(size=(5, 5)) for _ in range(2)]


# ─── Exact low-rank recovery ────────────────────────────────────────────────

def test_exact_low_rank_recovery() -> None:
    """A noise-free rank-3 tensor is recovered: fit > 0.999, averaged network atol 1e-5."""
    tensor, networks = make_rank_r_tensor(g=12, n=4, k=3, seed=0)
    frame = tensor_decompose_cp(
        networks,
        k=3,
        max_iter=1000,
        tol=1e-12,
        n_decimal=8,  # fine rounding so the 1e-5 comparison is meaningful
        random_state=0,
        verbose=False,
    )

    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (12, 12)
    assert list(frame.index) == list(range(12))
    assert list(frame.columns) == list(range(12))
    assert frame.to_numpy().dtype == np.float64

    # CP fit: 1 - ||T - T_hat|| / ||T||
    assert frame.attrs["cp_fit"] > 0.999
    assert frame.attrs["cp_iterations"] >= 1

    expected = reference_average(tensor, n_decimal=8)
    np.testing.assert_allclose(frame.to_numpy(), expected, atol=1e-5)

    # The averaged network is divided by max(abs()), so its largest entry is +-1.
    assert np.max(np.abs(frame.to_numpy())) == pytest.approx(1.0)


def test_exact_recovery_default_tolerance() -> None:
    """The default tol=1e-5 stops early but still reaches a high fit."""
    tensor, networks = make_rank_r_tensor(g=10, n=3, k=3, seed=1)
    frame = tensor_decompose_cp(
        networks, k=3, tol=1e-5, n_decimal=8, random_state=1, verbose=False
    )
    expected = reference_average(tensor, n_decimal=8)
    assert frame.attrs["cp_fit"] > 0.999
    np.testing.assert_allclose(frame.to_numpy(), expected, atol=1e-3)


# ─── DataFrame contract: names, attrs ───────────────────────────────────────

def test_gene_names_and_attrs() -> None:
    _, networks = make_rank_r_tensor(g=8, n=3, k=2, seed=2)
    names = [f"gene{i}" for i in range(8)]
    frame = tensor_decompose_cp(
        networks,
        gene_names=names,
        k=2,
        max_iter=500,
        tol=1e-10,
        n_decimal=3,
        random_state=2,
        verbose=False,
    )

    assert list(frame.index) == names
    assert list(frame.columns) == names
    fit = frame.attrs["cp_fit"]
    assert isinstance(fit, float)
    assert 0.0 <= fit <= 1.0
    assert frame.attrs["cp_norm_percent"] == pytest.approx(100.0 * fit)
    assert frame.attrs["cp_rank"] == 2
    assert frame.attrs["cp_iterations"] >= 1
    assert np.isfinite(frame.to_numpy()).all()


def test_dataframe_networks_accepted() -> None:
    """DataFrame inputs use their values exactly like numpy arrays."""
    _, networks = make_rank_r_tensor(g=6, n=3, k=2, seed=3)
    names = [f"g{i}" for i in range(6)]
    frames = [pd.DataFrame(net, index=names, columns=names) for net in networks]

    kwargs = dict(
        k=2,
        max_iter=500,
        tol=1e-10,
        n_decimal=6,
        random_state=3,
        verbose=False,
    )
    from_frames = tensor_decompose_cp(frames, gene_names=names, **kwargs)
    from_arrays = tensor_decompose_cp(networks, gene_names=names, **kwargs)
    pd.testing.assert_frame_equal(from_frames, from_arrays)


# ─── nDecimal rounding ──────────────────────────────────────────────────────

@pytest.mark.parametrize("n_decimal", [0, 1, 3])
def test_n_decimal_rounding(n_decimal: int) -> None:
    _, networks = make_rank_r_tensor(g=10, n=3, k=3, seed=4)
    frame = tensor_decompose_cp(
        networks,
        k=3,
        max_iter=200,
        tol=1e-8,
        n_decimal=n_decimal,
        random_state=4,
        verbose=False,
    )
    values = frame.to_numpy() * 10**n_decimal
    # Every value is an integer multiple of 10**-n_decimal.
    np.testing.assert_allclose(values, np.round(values), atol=1e-6)


def test_rounding_to_more_decimals_is_finer() -> None:
    _, networks = make_rank_r_tensor(g=8, n=3, k=2, seed=5)
    kwargs = dict(k=2, max_iter=300, tol=1e-10, random_state=5, verbose=False)
    coarse = tensor_decompose_cp(networks, n_decimal=1, **kwargs)
    fine = tensor_decompose_cp(networks, n_decimal=6, **kwargs)
    np.testing.assert_allclose(coarse.to_numpy(), np.round(fine.to_numpy(), 1), atol=1e-9)
    # Coarser rounding introduces at most half a quantum of error.
    assert np.max(np.abs(coarse.to_numpy() - fine.to_numpy())) <= 0.05 + 1e-9


# ─── Independent implementation: tensorly parafac ──────────────────────────

def test_matches_tensorly_parafac() -> None:
    """CP reconstruction and averaged network agree with tensorly's parafac."""
    tl = pytest.importorskip("tensorly")
    parafac = pytest.importorskip("tensorly.decomposition").parafac

    tensor, networks = make_rank_r_tensor(g=10, n=5, k=3, seed=6)
    frame = tensor_decompose_cp(
        networks,
        k=3,
        max_iter=1000,
        tol=1e-10,
        n_decimal=8,
        random_state=6,
        verbose=False,
    )

    weights, factors = parafac(
        tensor,
        rank=3,
        n_iter_max=1000,
        tol=1e-10,
        init="random",
        random_state=42,
        verbose=0,
    )
    reconstruction = tl.cp_to_tensor((weights, factors))
    tensorly_fit = 1.0 - float(tl.norm(tensor - reconstruction)) / float(tl.norm(tensor))

    # Same explained variance (rTensor's norm_percent), within numerical noise.
    assert abs(frame.attrs["cp_fit"] - tensorly_fit) < 1e-4

    # Same averaged, rescaled denoised network up to rounding.
    tensorly_average = reconstruction.mean(axis=-1)
    tensorly_average = tensorly_average / np.max(np.abs(tensorly_average))
    correlation = np.corrcoef(frame.to_numpy().ravel(), tensorly_average.ravel())[0, 1]
    assert correlation > 0.999
    np.testing.assert_allclose(frame.to_numpy(), tensorly_average, atol=1e-4)


# ─── Determinism ────────────────────────────────────────────────────────────

def test_determinism() -> None:
    _, networks = make_rank_r_tensor(g=8, n=4, k=3, seed=7)
    kwargs = dict(k=3, max_iter=1000, tol=1e-12, n_decimal=8, verbose=False)

    first = tensor_decompose_cp(networks, random_state=123, **kwargs)
    second = tensor_decompose_cp(networks, random_state=123, **kwargs)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert first.attrs == second.attrs

    # A different start may change the factors but not the recovered network.
    other = tensor_decompose_cp(networks, random_state=456, **kwargs)
    np.testing.assert_allclose(first.to_numpy(), other.to_numpy(), atol=1e-6)
    assert abs(first.attrs["cp_fit"] - other.attrs["cp_fit"]) < 1e-6


# ─── Edge cases ─────────────────────────────────────────────────────────────

def test_zero_tensor() -> None:
    frame = tensor_decompose_cp(
        [np.zeros((5, 5)) for _ in range(3)], k=3, verbose=False
    )
    assert frame.shape == (5, 5)
    np.testing.assert_array_equal(frame.to_numpy(), np.zeros((5, 5)))
    assert frame.attrs["cp_fit"] == 1.0
    assert frame.attrs["cp_norm_percent"] == pytest.approx(100.0)
    assert frame.attrs["cp_iterations"] == 0
    assert np.isfinite(frame.to_numpy()).all()


def test_single_network() -> None:
    """One network is still a (degenerate) tensor, rank-k reconstruction works."""
    rng = np.random.default_rng(8)
    network = rng.normal(size=(6, 6))
    frame = tensor_decompose_cp(
        [network], k=3, max_iter=200, tol=1e-8, n_decimal=3, verbose=False
    )
    assert frame.shape == (6, 6)
    assert frame.attrs["cp_iterations"] >= 1
    assert 0.0 <= frame.attrs["cp_fit"] <= 1.0


def test_larger_tensor_smoke() -> None:
    """Looping over the network dimension stays fast for a moderately large g."""
    rng = np.random.default_rng(9)
    g, n = 120, 8
    networks = [rng.normal(size=(g, g)) for _ in range(n)]
    frame = tensor_decompose_cp(
        networks, k=3, max_iter=5, tol=0.0, n_decimal=3, verbose=False
    )
    assert frame.shape == (g, g)
    assert np.isfinite(frame.to_numpy()).all()
    assert 0.0 <= frame.attrs["cp_fit"] <= 1.0


def test_verbose_output(capsys: pytest.CaptureFixture[str]) -> None:
    _, networks = make_rank_r_tensor(g=6, n=2, k=2, seed=10)
    tensor_decompose_cp(networks, k=2, max_iter=2, verbose=True)
    out = capsys.readouterr().out
    assert "CP decomposition" in out
    assert "norm explained" in out


# ─── Argument validation ────────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("networks", "kwargs", "message"),
    [
        ([], {}, "at least one network"),
        (np.zeros((4, 4)), {}, "single 2-D array"),
        ([np.zeros((4, 3))], {}, "must be square"),
        ([np.zeros((4, 4)), np.zeros((5, 5))], {}, "same shape"),
        ([np.array([["a", "b"], ["c", "d"]])], {}, "real numeric"),
        ([np.zeros((2, 2, 2))], {}, "2-D square matrix"),
        (None, {}, "non-empty sequence"),
        (_valid_networks(), {"k": 0}, "'k'"),
        (_valid_networks(), {"k": 2.5}, "'k'"),
        (_valid_networks(), {"max_iter": 0}, "max_iter"),
        (_valid_networks(), {"tol": -0.1}, "tol"),
        (_valid_networks(), {"n_decimal": -1}, "n_decimal"),
        (_valid_networks(), {"gene_names": ["a"]}, "gene_names"),
        (_valid_networks(), {"gene_names": ["a", "a", "b", "c", "d"]}, "duplicates"),
        (_valid_networks(), {"device": "not-a-device"}, "device"),
    ],
)
def test_validation_errors(networks, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        tensor_decompose_cp(networks, **kwargs)
