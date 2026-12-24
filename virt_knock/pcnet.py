"""Exact principal-component network construction (scTenifoldNet 1.4.3 port).

``pc_network_exact`` builds the gene co-expression network of scTenifoldNet
1.4.3's ``pcNet``:

    For every gene k, regress its standardized expression ``y`` on the
    leading ``n_comp`` principal components of all the *other* genes ``A``:

        beta_k = V diag(1 / s) U' y,      A = U diag(s) V'

    The resulting coefficient becomes the weight of the edge
    ``k -> j`` (row ``k`` = target gene, column ``j`` = regulator gene).

Running one economy SVD per gene is exact but slow.  Removing gene ``k`` from
the cell-by-cell Gram matrix changes it by the rank-one term ``y y'``, so
scTenifoldNet eigendecomposes the Gram matrix once and solves every per-gene
eigenproblem through the *secular equation* of ``D - z z'``.  This module is a
line-for-line port of that algorithm (``R/pcNet.R``, version 1.4.3).  The
result is mathematically identical to the naive per-gene SVD definition, up to
floating point error.

Unlike :func:`virt_knock.core.build_pc_networks` (randomized SVD on GPU), the
coefficients computed here are exact.

References
----------
* ``_recon/scTenifoldNet/R/pcNet.R`` (version 1.4.3): ``.pcNetStandardize``,
  ``.pcNetEigenBasis``, ``.pcNetCoefficients``, ``.pcNetSecularWeights``,
  ``.pcNetFilterEdges``.
* Osorio et al., Patterns (2022), scTenifoldKnk.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

try:  # torch is a hard dependency of virt_knock; the fallback keeps this
    import torch  # module usable in minimal environments
except Exception:  # pragma: no cover - defensive
    torch = None

from .prior import (
    PriorEdges,
    apply_prior_edges,
    parse_prior_edges,
    restrict_prior_edges,
)

__all__ = ["pc_network_exact"]

# R's .Machine$double.eps / .Machine$double.xmin
_DOUBLE_EPS = float(np.finfo(np.float64).eps)
_DOUBLE_XMIN = float(np.finfo(np.float64).tiny)

#: Default torch device, mirroring :mod:`virt_knock.core`.
if torch is not None:
    from ._device import DEVICE
else:  # pragma: no cover - defensive
    DEVICE = None


# ─── Input handling ─────────────────────────────────────────────────────────

def _as_genes_by_cells(data, gene_names=None):
    """Return ``(float64 genes x cells array, gene names or None)``."""
    names = None
    if isinstance(data, pd.DataFrame):
        names = np.asarray(data.index, dtype=object)
        x = data.to_numpy(dtype=np.float64)
    elif torch is not None and isinstance(data, torch.Tensor):  # pragma: no cover - GPU input
        x = data.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        x = np.asarray(data, dtype=np.float64)

    if x.ndim != 2:
        raise ValueError(f"data must be a 2-D genes x cells matrix. Got shape {x.shape}.")
    x = np.ascontiguousarray(x, dtype=np.float64)

    if gene_names is not None:
        gene_names = np.asarray(gene_names, dtype=object)
        if gene_names.ndim != 1 or gene_names.shape[0] != x.shape[0]:
            raise ValueError(
                "gene_names must be a 1-D sequence with one name per row of "
                f"data ({x.shape[0]}). Got shape {gene_names.shape}."
            )
        if names is None:
            names = gene_names
    return x, names


# ─── .pcNetStandardize ──────────────────────────────────────────────────────

def _standardize(x):
    """Standardize the non-constant genes over cells.

    Parameters
    ----------
    x : np.ndarray
        Genes x cells matrix.

    Returns
    -------
    x_std : np.ndarray
        ``cells x n_used`` matrix, each column mean 0 and sample sd 1
        (``ddof=1``), exactly as R's ``scale(t(X))``.
    non_constant : np.ndarray
        Boolean vector, one entry per input gene; ``False`` for genes whose
        values are all equal (for example, all zeros).
    """
    # Exact test, as in R: a gene is constant iff every value equals its first.
    first = x[:, :1]
    non_constant = np.any(x != first, axis=1)
    x_used = x[non_constant]

    n_cells = x_used.shape[1]
    means = x_used.mean(axis=1, keepdims=True)
    centered = x_used - means
    sds = np.sqrt(np.sum(centered * centered, axis=1, keepdims=True) / max(1, n_cells - 1))
    return (centered / sds).T, non_constant


# ─── .pcNetEigenBasis ───────────────────────────────────────────────────────

def _numpy_eigh(matrix):
    """Descending eigen-decomposition of a symmetric matrix (numpy fallback)."""
    values, vectors = np.linalg.eigh(matrix)
    return values[::-1].copy(), vectors[:, ::-1].copy()


def _eigen_basis(x_std, device=None):
    """Eigendecomposition of the Gram matrix ``X_std X_std'``.

    The smaller of the two Gram matrices is decomposed; both give the same
    eigenvalues ``d`` and the same ``Z``.

    Parameters
    ----------
    x_std : np.ndarray
        ``cells x n_used`` standardized expression matrix.
    device : str, torch.device or None
        Torch device used for the eigendecomposition.  ``None`` uses the
        module default (:data:`DEVICE`).

    Returns
    -------
    z : np.ndarray
        ``r x n_used`` matrix; column ``k`` is gene ``k`` in the eigenbasis
        (``Z = Q' X_std``, or ``diag(sqrt(d)) V'`` when genes are the small
        dimension).
    d : np.ndarray
        ``r`` eigenvalues in decreasing order, clamped to be non-negative.
    """
    x = np.ascontiguousarray(x_std, dtype=np.float64)
    n_cells, n_genes = x.shape

    if torch is not None:
        dev = DEVICE if device is None else torch.device(device)
        x_t = torch.from_numpy(x).to(dev)
        if n_cells <= n_genes:
            # Fewer cells than genes: eigen-decompose the cells x cells Gram
            # matrix and rotate X_std into that basis.
            values, vectors = torch.linalg.eigh(x_t @ x_t.T)
            d_t = values.flip(0).clamp_min(0.0)
            z_t = vectors.flip(1).T @ x_t
        else:
            # Fewer genes than cells: eigen-decompose the genes x genes Gram
            # matrix, then Z = diag(sqrt(d)) V'.
            values, vectors = torch.linalg.eigh(x_t.T @ x_t)
            d_t = values.flip(0).clamp_min(0.0)
            z_t = d_t.sqrt().unsqueeze(1) * vectors.flip(1).T
        return z_t.cpu().numpy(), d_t.cpu().numpy()

    if n_cells <= n_genes:  # pragma: no cover - numpy fallback
        values, vectors = _numpy_eigh(x @ x.T)
        d = np.clip(values, 0.0, None)
        z = vectors.T @ x
    else:  # pragma: no cover - numpy fallback
        values, vectors = _numpy_eigh(x.T @ x)
        d = np.clip(values, 0.0, None)
        z = np.sqrt(d)[:, None] * vectors.T
    return z, d


# ─── .pcNetSecularWeights ───────────────────────────────────────────────────

def _secular_weights(z, d, n_comp):
    """Solve the per-gene eigenproblems ``(D - z z') u = mu u``.

    Port of R's ``.pcNetSecularWeights`` (dlaed4-style secular equation,
    vectorized over genes).

    Parameters
    ----------
    z : np.ndarray
        ``r x n_genes`` matrix; column ``k`` is gene ``k`` in the Gram
        eigenbasis (``Z`` from :func:`_eigen_basis`).
    d : np.ndarray
        The ``r`` eigenvalues of the Gram matrix, in decreasing order.
    n_comp : int
        Number of principal components.

    Returns
    -------
    w : np.ndarray
        ``r x n_genes`` matrix.  Column ``k`` is
        ``w = sum_i u_i (u_i' z) / mu_i`` over the top ``n_comp`` eigenpairs
        ``(mu_i, u_i)`` of ``D - z z'``.  The coefficients of gene ``k`` are
        then ``Z' w``.
    """
    eps = _DOUBLE_EPS
    n_eig_input = z.shape[0]
    n_genes = z.shape[1]

    z = np.array(z, dtype=np.float64, copy=True)
    d = np.array(d, dtype=np.float64, copy=True)

    # With very few samples, every interval needs a lower end: the remaining
    # eigenvalues of the Gram matrix are zero.
    if n_eig_input < n_comp + 1:
        n_pad = n_comp + 1 - n_eig_input
        z = np.vstack([z, np.zeros((n_pad, n_genes), dtype=np.float64)])
        d = np.concatenate([d, np.zeros(n_pad, dtype=np.float64)])
    n_eig = z.shape[0]

    # A zero z_j means d_j is still an eigenvalue after removing the gene, with
    # an eigenvector that contributes nothing.  Rather than handle that case
    # separately, raise such entries to a negligible size, which gives the same
    # result through the general formula.
    tiny = np.sqrt(max(float(d[0]), _DOUBLE_XMIN)) * 1e-60
    near_zero = np.abs(z) < tiny
    if np.any(near_zero):
        z[near_zero] = np.where(z[near_zero] < 0, -tiny, tiny)
    z2 = z * z

    w = np.zeros((n_eig, n_genes), dtype=np.float64)
    all_genes = np.arange(n_genes)

    for i in range(n_comp):
        d_upper = d[i]
        d_lower = d[i + 1]
        gap = d_upper - d_lower

        # Equal eigenvalues: mu_i equals them and its eigenvector is orthogonal
        # to z, so it contributes nothing to w.
        if not gap > 0:
            continue

        # Eigenvalues >= d_upper are rows 0..i, the rest are <= d_lower.
        slice_above = slice(0, i + 1)
        slice_below = slice(i + 1, n_eig)

        # Pick the closer end as origin: f(midpoint) >= 0 means the root is in
        # the upper half of the interval.
        midpoint = d_lower + gap / 2
        near_upper = (1.0 - np.sum(z2 / (d[:, None] - midpoint), axis=0)) >= 0
        origin = np.where(near_upper, d_upper, d_lower)

        # Everything below is relative to origin (tau = mu - origin), per gene
        pole_lower = np.where(near_upper, -gap, 0.0)
        pole_upper = np.where(near_upper, 0.0, gap)
        bracket_lo = np.where(near_upper, -gap / 2, 0.0)
        bracket_hi = np.where(near_upper, 0.0, gap / 2)
        tau = (bracket_lo + bracket_hi) / 2
        d_minus_origin = d[:, None] - origin[None, :]

        active = all_genes.copy()
        for _ in range(300):
            tau_a = tau[active]
            gaps = d_minus_origin[:, active] - tau_a[None, :]
            terms = z2[:, active] / gaps             # z_j^2 / (d_j - mu)
            slopes = terms / gaps                    # z_j^2 / (d_j - mu)^2

            sum_above = np.sum(terms[slice_above, :], axis=0)
            slope_above = np.sum(slopes[slice_above, :], axis=0)
            sum_below = np.sum(terms[slice_below, :], axis=0)
            slope_below = np.sum(slopes[slice_below, :], axis=0)
            f = 1.0 - sum_above - sum_below

            # f is decreasing: f > 0 means the root is above tau, f < 0 below
            lo = bracket_lo[active]
            hi = bracket_hi[active]
            lo[f > 0] = tau_a[f > 0]
            hi[f < 0] = tau_a[f < 0]
            bracket_lo[active] = lo
            bracket_hi[active] = hi

            # Model: sum_below ~ a + b / (pole_lower - x),
            #        sum_above ~ c + e / (pole_upper - x), matching value and
            # slope at tau.  Solving model = 1 for x = tau + step gives
            #   A step^2 - B step + C = 0.
            to_lower = pole_lower[active] - tau_a
            to_upper = pole_upper[active] - tau_a
            a_coef = f + slope_below * to_lower + slope_above * to_upper
            b_coef = (
                a_coef * (to_lower + to_upper)
                - slope_below * to_lower * to_lower
                - slope_above * to_upper * to_upper
            )
            c_coef = f * to_lower * to_upper

            # Numerically stable quadratic roots; keep the one between the poles
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                sqrt_disc = np.sqrt(np.maximum(b_coef * b_coef - 4.0 * a_coef * c_coef, 0.0))
                half = (b_coef + np.where(b_coef >= 0, sqrt_disc, -sqrt_disc)) / 2
                root_1 = half / a_coef
                root_2 = c_coef / half
                step = np.where(
                    (~np.isnan(root_1)) & (root_1 > to_lower) & (root_1 < to_upper),
                    root_1,
                    root_2,
                )
                tau_new = tau_a + step

            # Fall back to bisection if the step leaves the bracket
            outside = np.isnan(tau_new) | (tau_new <= lo) | (tau_new >= hi)
            tau_new[outside] = (lo[outside] + hi[outside]) / 2

            exact = f == 0
            tau_new[exact] = tau_a[exact]
            converged = (
                exact
                | (np.abs(tau_new - tau_a) <= 4 * eps * np.abs(tau_new))
                | ((hi - lo) <= 4 * eps * np.maximum(np.abs(lo), np.abs(hi)))
            )

            tau[active] = tau_new
            active = active[~converged]
            if active.size == 0:
                break

        # Add this eigenpair's term v / (mu * ||v||^2) with v = z / (d - mu)
        mu = origin + tau
        v = z / (d_minus_origin - tau[None, :])
        w += v * (1.0 / (mu * np.sum(v * v, axis=0)))[None, :]

    return w[:n_eig_input, :]


# ─── GPU variant (torch, float64) ───────────────────────────────────────────

def _secular_weights_torch(z, d, n_comp, device):
    """Torch version of :func:`_secular_weights` (same arithmetic, on device)."""
    eps = _DOUBLE_EPS
    n_eig_input = z.shape[0]
    n_genes = z.shape[1]

    z = z.clone().to(device=device, dtype=torch.float64)
    d = d.clone().to(device=device, dtype=torch.float64)

    if n_eig_input < n_comp + 1:
        n_pad = n_comp + 1 - n_eig_input
        z = torch.cat([z, torch.zeros((n_pad, n_genes), dtype=torch.float64,
                                      device=device)], dim=0)
        d = torch.cat([d, torch.zeros(n_pad, dtype=torch.float64, device=device)])
    n_eig = z.shape[0]

    d0 = float(d[0])
    tiny = np.sqrt(max(d0, _DOUBLE_XMIN)) * 1e-60
    near_zero = z.abs() < tiny
    if bool(near_zero.any()):
        z = torch.where(near_zero, torch.where(z < 0, -tiny, tiny), z)
    z2 = z * z

    w = torch.zeros((n_eig, n_genes), dtype=torch.float64, device=device)
    all_genes = torch.arange(n_genes, device=device)

    for i in range(n_comp):
        d_upper = float(d[i])
        d_lower = float(d[i + 1])
        gap = d_upper - d_lower
        if not gap > 0:
            continue
        slice_above = slice(0, i + 1)
        slice_below = slice(i + 1, n_eig)

        midpoint = d_lower + gap / 2.0
        near_upper = (1.0 - (z2 / (d[:, None] - midpoint)).sum(dim=0)) >= 0
        origin = torch.where(
            near_upper,
            torch.full((n_genes,), d_upper, dtype=torch.float64, device=device),
            torch.full((n_genes,), d_lower, dtype=torch.float64, device=device),
        )
        zeros = torch.zeros(n_genes, dtype=torch.float64, device=device)
        pole_lower = torch.where(near_upper, torch.full_like(zeros, -gap), zeros)
        pole_upper = torch.where(near_upper, zeros, torch.full_like(zeros, gap))
        bracket_lo = torch.where(near_upper,
                                 torch.full_like(zeros, -gap / 2.0), zeros)
        bracket_hi = torch.where(near_upper, zeros,
                                 torch.full_like(zeros, gap / 2.0))
        tau = (bracket_lo + bracket_hi) / 2.0
        d_minus_origin = d[:, None] - origin[None, :]

        active = all_genes.clone()
        for _ in range(300):
            tau_a = tau[active]
            gaps = d_minus_origin[:, active] - tau_a[None, :]
            terms = z2[:, active] / gaps
            slopes = terms / gaps

            sum_above = terms[slice_above, :].sum(dim=0)
            slope_above = slopes[slice_above, :].sum(dim=0)
            sum_below = terms[slice_below, :].sum(dim=0)
            slope_below = slopes[slice_below, :].sum(dim=0)
            f = 1.0 - sum_above - sum_below

            lo = bracket_lo[active]
            hi = bracket_hi[active]
            lo = torch.where(f > 0, tau_a, lo)
            hi = torch.where(f < 0, tau_a, hi)
            bracket_lo[active] = lo
            bracket_hi[active] = hi

            to_lower = pole_lower[active] - tau_a
            to_upper = pole_upper[active] - tau_a
            a_coef = f + slope_below * to_lower + slope_above * to_upper
            b_coef = (
                a_coef * (to_lower + to_upper)
                - slope_below * to_lower * to_lower
                - slope_above * to_upper * to_upper
            )
            c_coef = f * to_lower * to_upper

            sqrt_disc = torch.sqrt(torch.clamp(
                b_coef * b_coef - 4.0 * a_coef * c_coef, min=0.0))
            half = (b_coef + torch.where(b_coef >= 0, sqrt_disc, -sqrt_disc)) / 2.0
            root_1 = half / a_coef
            root_2 = c_coef / half
            step = torch.where(
                torch.isnan(root_1).logical_not()
                & (root_1 > to_lower) & (root_1 < to_upper),
                root_1, root_2,
            )
            tau_new = tau_a + step

            outside = torch.isnan(tau_new) | (tau_new <= lo) | (tau_new >= hi)
            tau_new = torch.where(outside, (lo + hi) / 2.0, tau_new)
            exact = f == 0
            tau_new = torch.where(exact, tau_a, tau_new)
            converged = (
                exact
                | (torch.abs(tau_new - tau_a) <= 4 * eps * torch.abs(tau_new))
                | ((hi - lo) <= 4 * eps * torch.maximum(torch.abs(lo),
                                                       torch.abs(hi)))
            )
            tau[active] = tau_new
            active = active[~converged]
            if active.numel() == 0:
                break

        mu = origin + tau
        v = z / (d_minus_origin - tau[None, :])
        w += v * (1.0 / (mu * (v * v).sum(dim=0)))[None, :]

    return w[:n_eig_input, :]


def _bracketed_order_stats(flat, lower, upper):
    """Exact rank selection. Sampling only proposes a search interval."""
    n = flat.numel()
    # A regular stride can repeatedly land in the same columns for some
    # bootstrap sizes. Retry once with evenly spaced positions spanning
    # the full array. Both proposals are verified against every element.
    for attempt in range(2):
        if attempt == 0:
            sample = torch.sort(flat[::max(1, n // 524288)]).values
        else:
            if n <= 524288:
                break
            idx = torch.arange(524288, device=flat.device) * n // 524288
            sample = torch.sort(flat.index_select(0, idx)).values
        center = lower * (sample.numel() - 1) // max(1, n - 1)
        left = flat.min() if center - 1536 <= 0 else sample[center - 1536]
        right = (flat.max() if center + 1536 >= sample.numel() - 1
                 else sample[center + 1536])
        below = int((flat < left).sum(dtype=torch.int64))
        through = int((flat <= right).sum(dtype=torch.int64))
        if below <= lower and upper < through:
            if bool(left == right):
                return left, right
            if through - below <= 8_000_000:
                # Keep the mask but never form a full int64 sort permutation.
                ix = torch.nonzero((flat >= left) & (flat <= right)).flatten()
                values = torch.sort(flat.index_select(0, ix)).values
                return values[lower - below], values[upper - below]
    # Ties or strong periodic structure can defeat the proposed interval.
    return torch.kthvalue(flat, lower + 1).values, torch.kthvalue(flat, upper + 1).values


def _torch_quantile_linear(tensor, q):
    """Type-7 linear quantile of a 2-D tensor (``torch.quantile`` has a size
    limit that the gene x gene coefficient matrices exceed)."""
    flat = tensor.reshape(-1)
    n = int(flat.numel())

    position = float(q) * (n - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, n - 1)
    fraction = position - lower
    if 16_777_216 <= n < 2**31:
        lo, hi = _bracketed_order_stats(flat, lower, upper)
    else:
        values = torch.sort(flat).values
        lo, hi = values[lower], values[upper]
    return lo + (hi - lo) * fraction


def _pack_network(network, used):
    """Copy only retained entries. Restore constant genes as empty rows/columns."""
    from scipy.sparse import csr_matrix
    keep = np.flatnonzero(used)
    index = torch.as_tensor(keep, device=network.device, dtype=torch.int32)
    rows = np.zeros(len(used) + 1, dtype=np.int32)
    rows[keep + 1] = (network != 0).sum(1, dtype=torch.int32).cpu().numpy()
    np.cumsum(rows, out=rows)
    flat = network.reshape(-1)
    positions = torch.nonzero(flat).flatten()
    cols = index[positions.remainder(len(keep))].cpu().numpy()
    vals = flat.index_select(0, positions).cpu().numpy()
    return csr_matrix((vals, cols, rows), shape=(len(used), len(used)))


def _pc_network_exact_torch(x, gene_names, n_comp, q, scale_scores, symmetric,
                            prior_network, used, device, packed=False):
    """Exact pcNet on the GPU (torch float64); returns a numpy or CSR network."""
    genes, cells = x.shape
    device = torch.device(device)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)).to(device)

    first = xt[:, :1]
    non_constant = (xt != first).any(dim=1)
    n_used = int(non_constant.sum().item())
    if n_comp >= n_used:
        raise ValueError(
            "n_comp must be < number of non-constant genes "
            f"({n_used}). Got: {n_comp}"
        )
    if used is None:
        used = non_constant.detach().cpu().numpy()
    xu = xt[non_constant]
    mu = xu.mean(dim=1, keepdim=True)
    sd = torch.sqrt(((xu - mu) ** 2).sum(dim=1, keepdim=True)
                    / max(1, cells - 1))
    xs = ((xu - mu) / sd).T  # cells x genes

    if cells <= n_used:
        values, vectors = torch.linalg.eigh(xs @ xs.T)
        d = values.flip(0).clamp_min(0.0)
        z = vectors.flip(1).T @ xs
    else:
        values, vectors = torch.linalg.eigh(xs.T @ xs)
        d = values.flip(0).clamp_min(0.0)
        z = d.sqrt().unsqueeze(1) * vectors.flip(1).T

    weights = _secular_weights_torch(z, d, n_comp, device)
    n_used = int(z.shape[1])
    network = weights.T @ z
    diag_idx = torch.arange(n_used, device=device)
    network[diag_idx, diag_idx] = 0.0

    if symmetric:
        network = (network + network.T) / 2.0

    if scale_scores:
        max_abs = network.abs().max()
        if torch.isfinite(max_abs) and float(max_abs) > 0:
            network.div_(max_abs)

    prior_edges = None
    if prior_network is not None:
        full_edges = parse_prior_edges(prior_network, gene_names)
        prior_edges = restrict_prior_edges(full_edges, used)

    if 0.0 < q < 1.0:
        saved_pr = saved_pc = saved_pw = None
        if prior_edges is not None and prior_edges.rows.size > 0:
            pr = torch.as_tensor(prior_edges.rows, dtype=torch.long, device=device)
            pc = torch.as_tensor(prior_edges.cols, dtype=torch.long, device=device)
            pm = torch.as_tensor(prior_edges.counts, dtype=torch.float64, device=device)
            pw = network[pr, pc] * pm
            nz = pw != 0.0
            if bool(nz.any()):
                saved_pr, saved_pc, saved_pw = pr[nz], pc[nz], pw[nz]
            del pr, pc, pm, pw, nz
        try:
            threshold = _torch_quantile_linear(network.abs(), float(q))
            for block in network.split(2048):
                block.masked_fill_(block.abs() < threshold, 0.0)
            if saved_pw is not None:
                network[saved_pr, saved_pc] = saved_pw
                del saved_pr, saved_pc, saved_pw
            if packed and network.numel() < 2**31:
                return _pack_network(network, used)
            network_np = network.detach().cpu().numpy()
        except RuntimeError:
            # torch.quantile/sort limits on very large tensors: filter on CPU
            network_np = network.detach().cpu().numpy()
            abs_network = np.abs(network_np)
            network_np[abs_network < np.nanquantile(abs_network, q)] = 0.0
            if saved_pw is not None:
                network_np[
                    saved_pr.detach().cpu().numpy(),
                    saved_pc.detach().cpu().numpy(),
                ] = saved_pw.detach().cpu().numpy()
    else:
        if packed and network.numel() < 2**31:
            return _pack_network(network, used)
        network_np = network.detach().cpu().numpy()

    if n_used < genes:
        full = np.zeros((genes, genes), dtype=np.float64)
        used_index = np.flatnonzero(used)
        full[np.ix_(used_index, used_index)] = network_np
        network_np = full
    return np.asarray(network_np, dtype=np.float64)


def pc_network_exact(
    data,
    n_comp: int = 3,
    q: float = 0.95,
    scale_scores: bool = True,
    symmetric: bool = False,
    gene_names: Optional[Sequence] = None,
    device=None,
    prior_network=None,
    *, _packed=False,
) -> np.ndarray:
    """Exact principal-component regression network (``scTenifoldNet::pcNet``).

    Row ``k`` holds the regression coefficients of gene ``k`` regressed on the
    leading ``n_comp`` principal components of all the other genes; entry
    ``[k, j]`` is therefore the coefficient of regulator gene ``j`` in the
    regression of target gene ``k`` (the diagonal is zero).  This matches the
    orientation of ``pcNet`` in scTenifoldNet 1.4.3.

    Parameters
    ----------
    data : array-like, pandas.DataFrame or torch.Tensor
        Genes x cells expression matrix.  For a DataFrame, the index provides
        the gene names.
    n_comp : int, default 3
        Number of principal components per gene regression.  Must be at least
        2 and smaller than the number of non-constant genes.
    q : float, default 0.95
        Quantile used to drop weak edges.  Edges whose absolute weight is
        strictly below the ``q``-th quantile (R type-7 linear quantile) are set
        to zero.  Values of 0 or 1 disable filtering.
    scale_scores : bool, default True
        Divide the network by its largest absolute value so that weights lie
        in ``[-1, 1]``.
    symmetric : bool, default False
        Replace the network ``A`` by ``(A + A') / 2``.
    gene_names : sequence of str, optional
        Gene names.  Used for validation (and to label a DataFrame input that
        has none); the returned array carries no labels.
    device : str or torch.device, optional
        Device for the Gram eigendecomposition.  ``None`` uses the module
        default (CUDA when available, otherwise CPU).
    prior_network : DataFrame, dict, PriorEdges or array-like, optional
        Prior gene regulatory network: two columns (regulators, targets).
        Edges listed here keep their regression weight when the quantile filter
        would remove them; an edge listed several times is weighted by its
        multiplicity.  Unknown gene names are ignored.  As in
        scTenifoldNet 1.4.3, a prior edge (r, t) is applied at
        ``network[r, t]``; the prior has no effect when filtering is disabled
        (``q <= 0`` or ``q >= 1``).

    Returns
    -------
    np.ndarray
        ``(n_genes, n_genes)`` float64 network, with all input genes in rows
        and columns.  Constant genes (all values equal, for example all zeros)
        have no edges: their rows and columns are zero.

    Notes
    -----
    The computation is mathematically identical to running one truncated
    (economy) SVD per gene, but uses a single Gram eigendecomposition plus the
    secular equation of ``D - z z'`` per gene, as in scTenifoldNet 1.4.3.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.poisson(5.0, size=(20, 50))          # genes x cells
    >>> net = pc_network_exact(X, n_comp=3, q=0.0)
    >>> net.shape
    (20, 20)
    """
    x, _names = _as_genes_by_cells(data, gene_names)
    n_genes, n_cells = x.shape
    try:
        n_comp = int(n_comp)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        raise ValueError(f"n_comp must be an integer. Got: {n_comp!r}") from None
    if n_comp < 2:
        raise ValueError(f"n_comp must be >= 2. Got: {n_comp}")

    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1]. Got: {q}")

    if n_cells < 1:
        raise ValueError(f"data must have at least one cell/column. Got shape {x.shape}.")

    prior_edges = None
    if prior_network is not None:
        if _names is None and not isinstance(prior_network, PriorEdges):
            raise ValueError(
                "gene names are required when a prior network is supplied"
            )
        prior_edges = parse_prior_edges(prior_network, _names)

    # CUDA path: standardization, secular solve, coefficient product, sparse
    # prior restoration and quantile filter all run in float64 on the device;
    # fall back to NumPy only on CUDA runtime failure.
    if torch is not None and torch.cuda.is_available():
        dev = DEVICE if device is None else torch.device(device)
        if dev.type == "cuda":
            names = (list(_names) if _names is not None
                     else [str(i) for i in range(n_genes)])
            try:
                return _pc_network_exact_torch(
                    x, names, n_comp, q, scale_scores, symmetric,
                    prior_edges, None, dev, _packed,
                )
            except (RuntimeError, NotImplementedError) as exc:
                warnings.warn(
                    f"pcNet GPU path failed ({exc}); falling back to NumPy.",
                    UserWarning,
                )

    # Constant genes (e.g. all zeros) are set aside; everything up to the final
    # step works on the remaining genes only.
    x_std, used = _standardize(x)
    n_used = int(used.sum())
    if n_comp >= n_used:
        raise ValueError(
            "n_comp must be < number of non-constant genes "
            f"({n_used}). Got: {n_comp}"
        )

    restricted_prior = (
        restrict_prior_edges(prior_edges, used) if prior_edges is not None else None
    )

    basis_z, basis_d = _eigen_basis(x_std, device=device)
    weights = _secular_weights(basis_z, basis_d, n_comp)

    # Row k = coefficients of gene k (crossprod of W and Z in R).
    network = weights.T @ basis_z
    np.fill_diagonal(network, 0.0)

    # Post-processing, in the same order as pcNet 1.4.3.
    if symmetric:
        network = (network + network.T) / 2.0

    if scale_scores:
        max_abs_value = np.nanmax(np.abs(network))
        if np.isfinite(max_abs_value) and max_abs_value > 0:
            network = network / max_abs_value

    network = apply_prior_edges(network, q, restricted_prior)

    # Re-expand the network of the non-constant genes to all input genes.
    if n_used < n_genes:
        full = np.zeros((n_genes, n_genes), dtype=np.float64)
        used_index = np.flatnonzero(used)
        full[np.ix_(used_index, used_index)] = network
        network = full

    return np.asarray(network, dtype=np.float64)
