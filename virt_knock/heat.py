"""
Heat-kernel manifold alignment and knockout direction (scTenifoldKnk 2.0).

Reference
---------
Port of ``R/heatKernel.R`` from scTenifoldKnk 2.0.0 (Osorio et al.,
Patterns, 2022): ``heatKernel()``, ``.logCPM()``, ``.regressLibSize()``,
``.kernelEffect()``, ``hkManifoldAlignment()`` and ``knockoutDirection()``.

The heat kernel of a gene-gene matrix ``X`` is

    H = sum_k exp(t * (lambda_k / lambda_max - 1)) v_k v_k^T

where ``X = sum_k lambda_k v_k v_k^T`` is the eigendecomposition of the
symmetric part of ``X``. Row ``i`` of ``H`` describes how a change in gene
``i`` diffuses over the whole network; larger ``t`` concentrates the kernel
on the dominant network modules. The kernel is computed once and every
knockout is read from its rows, which makes transcriptome-wide perturbation
efficient.

All internal numerical work is done in ``float64`` for parity with R; the
eigendecomposition runs through ``torch.linalg.eigh`` on the module-level
``DEVICE`` (CUDA when available, CPU otherwise; override with the
``VIRT_KNOCK_DEVICE`` environment variable), with a ``numpy`` fallback. The
gene-gene Pearson correlation matrix behind :func:`knockout_direction` is
likewise formed on ``DEVICE`` in ``float64``, gene block by gene block, with
the same ``numpy`` fallback.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ._device import DEVICE

__all__ = [
    "DEVICE",
    "heat_kernel",
    "log_cpm",
    "regress_lib_size",
    "kernel_effect",
    "hk_manifold_alignment",
    "knockout_direction",
]

_Matrix = Union[np.ndarray, pd.DataFrame]
_Stats = Dict[str, Any]


# ─── Small validation / conversion helpers ──────────────────────────────────

def _validate_t(t: Any) -> float:
    """Validate the diffusion time like R's ``heatKernel`` does."""
    message = "'t' must be a single non-negative number"
    if isinstance(t, (bool, np.bool_)) or isinstance(t, (str, bytes)):
        raise ValueError(message)
    if np.ndim(t) != 0:
        raise ValueError(message)
    try:
        value = float(t)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(message)
    return value


def _as_float_matrix(value: Any, name: str) -> np.ndarray:
    """Convert ``value`` to a 2-D float64 numpy array (DataFrames included)."""
    try:
        if isinstance(value, pd.DataFrame):
            array = value.to_numpy(dtype=np.float64)
        else:
            array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a numeric matrix") from exc
    if array.ndim != 2:
        raise ValueError(f"'{name}' must be a 2-D matrix")
    return array


def _as_gene_list(value: Any, name: str = "'genes'") -> List[Any]:
    """Normalise a gene name or a sequence of gene names to a list."""
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, (pd.Series, pd.Index)):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist() if value.ndim > 0 else [value.item()]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise TypeError(f"{name} must be a sequence of gene names")


def _as_ko_sets(gKOs: Any) -> List[List[Any]]:
    """Normalise ``gKO`` the way R's ``as.list()`` does.

    A single gene name, or a flat sequence of gene names, means one knockout
    per gene; a nested sequence means one multi-gene knockout per element.
    """
    if gKOs is None:
        return []
    if isinstance(gKOs, (str, bytes)):
        return [[gKOs]]
    if isinstance(gKOs, np.ndarray):
        gKOs = gKOs.tolist() if gKOs.ndim > 0 else [gKOs.item()]
    elif isinstance(gKOs, (pd.Series, pd.Index)):
        gKOs = list(gKOs)
    if not isinstance(gKOs, (list, tuple)):
        raise TypeError(
            "'gKO' must be a gene name, a sequence of gene names, or a list "
            "of gene sets"
        )
    sets: List[List[Any]] = []
    for item in gKOs:
        if isinstance(item, (str, bytes)):
            sets.append([item])
        elif isinstance(item, np.ndarray):
            values = item.tolist() if item.ndim > 0 else [item.item()]
            sets.append(_check_gene_set(values))
        elif isinstance(item, (list, tuple, pd.Series, pd.Index)):
            sets.append(_check_gene_set(list(item)))
        else:
            raise TypeError(f"invalid knockout specification: {item!r}")
    return sets


def _check_gene_set(values: Sequence[Any]) -> List[Any]:
    if len(values) == 0:
        raise ValueError("a knockout gene set must not be empty")
    return list(values)


def _ko_names(ko_sets: Sequence[Sequence[Any]]) -> List[str]:
    """Row names of a knockout matrix: genes joined with '+'."""
    return ["+".join(str(gene) for gene in ko) for ko in ko_sets]


def _unique(values: Sequence[Any]) -> List[Any]:
    """Unique values preserving first-occurrence order (R's setdiff order)."""
    return list(dict.fromkeys(values))


def _is_symmetric(matrix: np.ndarray, tol_factor: float = 100.0) -> bool:
    """R's ``isSymmetric`` check (relative tolerance)."""
    scale = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    if scale == 0.0:
        return True
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    return asymmetry <= tol_factor * np.finfo(np.float64).eps * scale


def _eigh_symmetric(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenvalues/vectors of a symmetric float64 matrix (torch, numpy fallback).

    ``torch.linalg.eigh`` is run on :data:`DEVICE`; if that is unavailable or
    the device does not support float64, LAPACK through numpy is used instead.
    Both return eigenvalues in ascending order.
    """
    matrix = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
    try:
        tensor = torch.from_numpy(matrix).to(dtype=torch.float64, device=DEVICE)
        values, vectors = torch.linalg.eigh(tensor)
        return (
            values.detach().cpu().numpy(),
            vectors.detach().cpu().numpy(),
        )
    except (RuntimeError, NotImplementedError, AssertionError):
        values, vectors = np.linalg.eigh(matrix)
        return values, vectors


def _get_stat(stats: _Stats, key: str) -> Any:
    if not isinstance(stats, dict) or key not in stats:
        raise ValueError(f"'stats' must be a dict with a {key!r} entry")
    return stats[key]


def _stats_genes(stats: _Stats) -> List[Any]:
    """Gene names of a ``log_cpm`` stats dict (positional names as fallback)."""
    genes = stats.get("genes") if isinstance(stats, dict) else None
    if genes is not None:
        return list(genes)
    mu = np.asarray(stats["mu"]).reshape(-1)
    return list(range(mu.shape[0]))


def _matrix_and_gene_names(
    value: _Matrix, default_genes: Optional[Sequence[Any]]
) -> Tuple[np.ndarray, List[Any]]:
    """Return a square matrix and its gene names (rows == columns)."""
    if isinstance(value, pd.DataFrame):
        if value.shape[0] != value.shape[1]:
            raise ValueError("'H' must be a square matrix")
        genes = list(value.index)
        columns = list(value.columns)
        if columns != genes:
            if len(columns) == len(genes) and set(columns) == set(genes):
                value = value.loc[genes, genes]
            else:
                raise ValueError("'H' must have identical row and column names")
        return value.to_numpy(dtype=np.float64), genes
    matrix = _as_float_matrix(value, "H")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("'H' must be a square matrix")
    if default_genes is None:
        genes = list(range(matrix.shape[0]))
    else:
        genes = list(default_genes)
        if len(genes) != matrix.shape[0]:
            raise ValueError(
                f"'H' has {matrix.shape[0]} rows but {len(genes)} gene names "
                "were supplied"
            )
    return matrix, genes


# ─── 1. Heat kernel ─────────────────────────────────────────────────────────

def _symmetrize_owned(a, block=2048):
    """Average paired tiles without allocating another full square matrix."""
    for i in range(0, len(a), block):
        u = slice(i, i + block)
        for j in range(0, i + 1, block):
            v = slice(j, j + block)
            mean = (a[u, v] + a[v, u].T).mul_(.5)
            a[u, v].copy_(mean)
            if i != j:
                a[v, u].copy_(mean.T)


def _heat_kernel_torch(matrix_t: "torch.Tensor", t: float,
                       symmetric: bool = True) -> "torch.Tensor":
    """Heat kernel of a float64 torch matrix, entirely on its device."""
    if symmetric:
        matrix_t = (matrix_t + matrix_t.T) / 2.0
    if matrix_t.is_cuda and len(matrix_t) >= 8192 and not matrix_t.requires_grad:
        # Private symmetric work buffer, column-major storage for cuSOLVER.
        buf = matrix_t.T if matrix_t.is_contiguous() else matrix_t
        values = torch.empty(len(buf), dtype=buf.dtype, device=buf.device)
        torch.cuda.empty_cache()
        values, vectors = torch.linalg.eigh(buf, out=(values, buf))
    else:
        values, vectors = torch.linalg.eigh(matrix_t)
    lambda_max = values.max()
    if not bool(torch.isfinite(lambda_max)) or float(lambda_max) <= 0.0:
        raise ValueError("The largest eigenvalue of 'X' must be positive")
    if t == 0.0:
        return torch.eye(matrix_t.shape[0], dtype=torch.float64,
                         device=matrix_t.device)
    weights = torch.exp(t * (values / lambda_max - 1.0))
    if len(values) < 8192:
        return (vectors * weights) @ vectors.T
    result = torch.empty_like(vectors, memory_format=torch.contiguous_format)
    for i in range(0, len(values), 2048):
        rows = slice(i, i + 2048)
        torch.mm(vectors[rows] * weights, vectors.T, out=result[rows])
    return result


def heat_kernel(X: _Matrix, t: float = 10.0, symmetric: bool = True,
                device=None, return_tensor: bool = False):
    """Spectral heat kernel of a gene-gene matrix.

    Computes ``H = sum_k exp(t * (lambda_k / lambda_max - 1)) v_k v_k^T`` from
    the eigendecomposition of ``X``, as in scTenifoldKnk's ``heatKernel``.

    Parameters
    ----------
    X : array_like or pandas.DataFrame
        Square gene-gene matrix (network or correlation matrix).
    t : float, default 10.0
        Non-negative diffusion time. ``t = 0`` returns the exact identity.
    symmetric : bool, default True
        If True, ``X`` is replaced by its symmetric part ``(X + X.T) / 2``
        before the eigendecomposition (needed for directed networks such as
        the scTenifoldKnk WT network). If False, ``X`` must already be
        symmetric.
    device : str or torch.device, optional
        Device for the eigendecomposition and the reconstruction matmul.
        ``None`` uses the module default (CUDA when available, otherwise CPU).
    return_tensor : bool, default False
        Return the float64 torch tensor on ``device`` instead of a NumPy array.
        Use this to keep the kernel on the GPU for
        :func:`hk_manifold_alignment(..., H=...)`.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Square float64 heat kernel of the same dimension as ``X``.

    Raises
    ------
    ValueError
        If ``t`` is not a single non-negative number, ``X`` is not a square
        numeric matrix, ``X`` is not symmetric when ``symmetric=False``, or
        the largest eigenvalue of ``X`` is not positive.
    """
    t_value = _validate_t(t)
    matrix = _as_float_matrix(X, "X")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("'X' must be a square matrix")
    if matrix.shape[0] == 0:
        raise ValueError("'X' must be a square matrix with at least one row")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("'X' contains non-finite values")

    if symmetric:
        # R: X <- (X + t(X)) / 2
        matrix = (matrix + matrix.T) / 2.0
    elif not _is_symmetric(matrix):
        raise ValueError("'X' is not symmetric; use 'symmetric = True'")

    if return_tensor and torch is not None:
        dev = DEVICE if device is None else torch.device(device)
        matrix_t = torch.from_numpy(
            np.ascontiguousarray(matrix, dtype=np.float64)).to(dev)
        return _heat_kernel_torch(matrix_t, t_value, symmetric=False)

    if torch is not None:
        dev = DEVICE if device is None else torch.device(device)
        if dev.type == "cuda":
            try:
                matrix_t = torch.from_numpy(
                    np.ascontiguousarray(matrix, dtype=np.float64)).to(dev)
                kernel = _heat_kernel_torch(matrix_t, t_value, symmetric=False)
                return kernel.detach().cpu().numpy()
            except (RuntimeError, NotImplementedError):
                pass  # fall back to the NumPy/Numpy-eigh route below

    values, vectors = _eigh_symmetric(matrix)
    lambda_max = float(values.max())
    if not np.isfinite(lambda_max) or lambda_max <= 0.0:
        raise ValueError("The largest eigenvalue of 'X' must be positive")
    if t_value == 0.0:
        return np.eye(matrix.shape[0], dtype=np.float64)

    # R: H <- E$vectors %*% (w * t(E$vectors))
    # = V %*% diag(w) %*% t(V) = (V * w) %*% t(V) with w scaling the columns
    weights = np.exp(t_value * (values / lambda_max - 1.0))
    return (vectors * weights) @ vectors.T


# ─── 2. log1p(CPM) statistics ──────────────────────────────────────────────

def log_cpm(
    counts: _Matrix,
    genes: Optional[Sequence[Any]] = None,
    return_L: bool = True,
    chunk_size: int = 2048,
) -> Dict[str, Any]:
    """Per-gene log1p(CPM) of selected genes and their mean/sd.

    Port of R's ``.logCPM``. Library sizes are the column sums of the *full*
    counts matrix.  Only the requested gene rows are converted to float64 (the
    full matrix is never densified), the log1p(CPM) transform is done in place,
    and the standard deviations are accumulated in row blocks instead of
    creating a second full-size temporary.

    Parameters
    ----------
    counts : pandas.DataFrame or array_like
        Raw counts, genes x cells.
    genes : sequence, optional
        Genes to keep, in output order. Defaults to all genes of ``counts``.
        When ``counts`` has no gene names these must be row indices.
    return_L : bool, default True
        Include the log1p(CPM) matrix in the result.  Set False when only
        ``mu``/``sd`` are needed (e.g. :func:`hk_manifold_alignment`) to avoid
        retaining a large array.
    chunk_size : int
        Rows per block when accumulating the standard deviations.

    Returns
    -------
    dict
        ``{"L", "mu", "sd", "lib_size", "genes"}``:

        - ``L``: float64 matrix (len(genes) x n_cells) of log1p(CPM), or
          ``None`` when ``return_L=False``,
        - ``mu``: per-gene mean of ``L``,
        - ``sd``: per-gene population standard deviation of ``L``
          (divide by n, not n - 1); zero variance becomes NaN,
        - ``lib_size``: column sums of the full counts matrix,
        - ``genes``: the gene names in row order (extra, used for lookup).
    """
    all_genes = list(counts.index) if isinstance(counts, pd.DataFrame) else None
    if all_genes is None:
        matrix = _as_float_matrix(counts, "counts")
        if matrix.ndim != 2:
            raise ValueError("'counts' must be a 2-D matrix")
        if matrix.shape[0] == 0:
            raise ValueError("'counts' must contain at least one gene")

    if genes is None:
        if all_genes is None:
            raise ValueError(
                "'genes' is required when 'counts' does not provide gene names"
            )
        gene_names = all_genes
    else:
        gene_names = _as_gene_list(genes)

    if all_genes is not None:
        position = {}
        for index, name in enumerate(all_genes):
            position.setdefault(name, index)
        missing = [gene for gene in gene_names if gene not in position]
        if missing:
            raise ValueError(
                "The following genes are not present in 'counts': "
                + ", ".join(str(g) for g in missing)
            )
        rows = [position[gene] for gene in gene_names]
        subset = counts.iloc[rows, :].to_numpy(dtype=np.float64)
        lib_size = np.asarray(counts.sum(axis=0),
                              dtype=np.float64).reshape(-1)
    else:
        try:
            rows = np.asarray([int(gene) for gene in gene_names], dtype=int)
        except (TypeError, ValueError):
            raise ValueError(
                "'genes' must be row indices when 'counts' has no gene names"
            ) from None
        if rows.size and (rows.min() < 0 or rows.max() >= matrix.shape[0]):
            raise ValueError("gene index out of range in 'genes'")
        subset = np.ascontiguousarray(matrix[rows, :], dtype=np.float64)
        gene_names = [int(gene) for gene in gene_names]
        lib_size = np.asarray(matrix.sum(axis=0), dtype=np.float64).reshape(-1)

    n_genes, n_cells = subset.shape
    L = np.array(subset, dtype=np.float64, order="C", copy=True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        L /= lib_size[None, :]
        L *= 1e6
        np.log1p(L, out=L)

    mu = L.mean(axis=1)
    sd = np.empty(n_genes, dtype=np.float64)
    chunk = max(1, int(chunk_size))
    with np.errstate(invalid="ignore", over="ignore"):
        for start in range(0, n_genes, chunk):
            stop = min(start + chunk, n_genes)
            centred = L[start:stop, :] - mu[start:stop, None]
            sd[start:stop] = np.sqrt(
                np.einsum("ij,ij->i", centred, centred) / n_cells
            )
    sd = np.where(sd == 0.0, np.nan, sd)

    return {
        "L": L if return_L else None,
        "mu": mu,
        "sd": sd,
        "lib_size": lib_size,
        "genes": list(gene_names),
    }

def regress_lib_size(stats: _Stats) -> np.ndarray:
    """Residuals of log1p(CPM) after regressing out log library size.

    Port of R's ``.regressLibSize``: for each gene, ``L - mu`` is regressed on
    the centred log library size with an intercept (by OLS) and the residuals
    are returned, removing the sequencing-depth axis from gene-gene
    correlations.

    Parameters
    ----------
    stats : dict
        Output of :func:`log_cpm`.

    Returns
    -------
    numpy.ndarray
        Residual matrix with the shape of ``stats["L"]``.
    """
    L = np.asarray(_get_stat(stats, "L"), dtype=np.float64)
    if L.ndim != 2:
        raise ValueError("'stats[\"L\"]' must be a 2-D matrix")
    mu = np.asarray(_get_stat(stats, "mu"), dtype=np.float64).reshape(-1)
    lib_size = np.asarray(_get_stat(stats, "lib_size"), dtype=np.float64).reshape(-1)
    if mu.shape[0] != L.shape[0]:
        raise ValueError("'stats[\"mu\"]' does not match 'stats[\"L\"]'")
    if lib_size.shape[0] != L.shape[1]:
        raise ValueError("'stats[\"lib_size\"]' does not match 'stats[\"L\"]'")

    # R: Lc <- S$L - S$mu
    centred = L - mu[:, None]
    if lib_size.size == 0:
        return centred
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.log(lib_size)
        ll = ll - ll.mean()
        denominator = float(np.sum(ll * ll))
    if not np.isfinite(denominator):
        raise ValueError(
            "cannot regress library size: 'lib_size' contains zeros or "
            "non-finite values"
        )
    if denominator == 0.0:
        # R: if (sum(ll^2) == 0) return(Lc)
        return centred
    # R: beta <- as.numeric(Lc %*% ll) / sum(ll^2); Lc - outer(beta, ll)
    beta = (centred @ ll) / denominator
    return centred - np.outer(beta, ll)


# Module-level alias: knockout_direction() has a boolean parameter named
# ``regress_lib_size`` that shadows this function inside its body.
_regress_lib_size_impl = regress_lib_size


# ─── 3. Kernel effect of a knockout ────────────────────────────────────────

def kernel_effect(
    H: _Matrix, stats: _Stats, gKOs: Any, return_tensor: bool = False
):
    """Signed expression change of every gene for each knockout.

    Port of R's ``.kernelEffect``. For a knockout set ``ko``::

        w[x] = -mean(x) / sd(x)          (NaN -> 0)
        delta[g] = sum_x w[x] * H[x, g] * sd(g)     (NaN -> 0)

    Parameters
    ----------
    H : array_like, pandas.DataFrame or torch.Tensor
        Heat kernel (genes x genes), e.g. from :func:`heat_kernel`.  A torch
        tensor keeps the computation on the GPU; in that case its rows/columns
        must follow ``stats["genes"]``.
    stats : dict
        Output of :func:`log_cpm` (gene names are taken from ``stats["genes"]``
        unless ``H`` is a DataFrame, whose index then defines them).
    gKOs : list
        One element per knockout; each element is a gene name or a sequence
        of gene names.
    return_tensor : bool, default False
        Return the float64 torch tensor on the device instead of a NumPy array.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Matrix (n_knockouts x n_genes) of signed changes.
    """
    mu_raw = np.asarray(_get_stat(stats, "mu"), dtype=np.float64).reshape(-1)
    sd_raw = np.asarray(_get_stat(stats, "sd"), dtype=np.float64).reshape(-1)
    if mu_raw.shape != sd_raw.shape:
        raise ValueError("'stats[\"mu\"]' and 'stats[\"sd\"]' must have equal length")

    stats_genes = _stats_genes(stats)
    if torch is not None and (torch.is_tensor(H) or return_tensor):
        if torch.is_tensor(H):
            if H.ndim != 2 or H.shape[0] != H.shape[1]:
                raise ValueError("'H' must be a square matrix")
            h_genes = list(stats_genes)
            if H.shape[0] != len(h_genes):
                raise ValueError(
                    "'H' has a different number of genes than 'stats'"
                )
            matrix_t = H.to(dtype=torch.float64)
        else:
            matrix_raw, h_genes = _matrix_and_gene_names(H, stats_genes)
            matrix_t = torch.tensor(matrix_raw, dtype=torch.float64,
                                    device=DEVICE)
        if len(h_genes) == len(stats_genes) and list(h_genes) == list(stats_genes):
            mu, sd = mu_raw, sd_raw
        else:
            if set(stats_genes) != set(h_genes):
                missing = [g for g in h_genes if g not in set(stats_genes)]
                raise ValueError(
                    "The following genes are not present in 'stats': "
                    + ", ".join(str(g) for g in _unique(missing))
                )
            position = {gene: index for index, gene in enumerate(stats_genes)}
            order = [position[gene] for gene in h_genes]
            mu, sd = mu_raw[order], sd_raw[order]
        mu_t = torch.tensor(mu, dtype=torch.float64, device=matrix_t.device)
        sd_t = torch.tensor(sd, dtype=torch.float64, device=matrix_t.device)
        ko_sets = _as_ko_sets(gKOs)
        gene_position = {gene: index for index, gene in enumerate(h_genes)}
        ko_indices = []
        for ko in ko_sets:
            missing = [g for g in ko if g not in gene_position]
            if missing:
                raise ValueError(
                    "The following genes are not present in 'H': "
                    + ", ".join(str(g) for g in _unique(missing))
                )
            ko_indices.append([gene_position[g] for g in ko])
        effect_t = _kernel_effect_torch(matrix_t, mu_t, sd_t, ko_indices)
        return effect_t if return_tensor else effect_t.detach().cpu().numpy()

    matrix, h_genes = _matrix_and_gene_names(H, stats_genes)

    # Align stats to the gene order of H (R indexes by name).
    if len(h_genes) == len(stats_genes) and list(h_genes) == list(stats_genes):
        mu, sd = mu_raw, sd_raw
    else:
        if set(stats_genes) != set(h_genes):
            missing = [gene for gene in h_genes if gene not in set(stats_genes)]
            raise ValueError(
                "The following genes are not present in 'stats': "
                + ", ".join(str(gene) for gene in _unique(missing))
            )
        position = {gene: index for index, gene in enumerate(stats_genes)}
        order = [position[gene] for gene in h_genes]
        mu, sd = mu_raw[order], sd_raw[order]

    ko_sets = _as_ko_sets(gKOs)
    gene_position = {gene: index for index, gene in enumerate(h_genes)}
    n_genes = matrix.shape[0]

    # Per-knockout loop: each row only touches the genes of its knockout set,
    # so an all-gene screen costs O(n_genes^2) rather than O(n_genes^3).
    out = np.empty((len(ko_sets), n_genes), dtype=np.float64)
    for row, ko in enumerate(ko_sets):
        missing = [gene for gene in ko if gene not in gene_position]
        if missing:
            raise ValueError(
                "The following genes are not present in 'H': "
                + ", ".join(str(gene) for gene in _unique(missing))
            )
        indices = np.asarray([gene_position[gene] for gene in ko], dtype=int)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = -mu[indices] / sd[indices]
        w = np.where(np.isnan(w), 0.0, w)
        if indices.size == 1:
            out[row] = w[0] * matrix[indices[0]] * sd
        else:
            out[row] = (w @ matrix[indices, :]) * sd
    return np.where(np.isnan(out), 0.0, out)


def _kernel_effect_torch(H_t: "torch.Tensor", mu_t: "torch.Tensor",
                         sd_t: "torch.Tensor",
                         ko_indices: Sequence) -> "torch.Tensor":
    """Torch version of :func:`kernel_effect`, fully on the device."""
    if all(len(indices) == 1 for indices in ko_indices):
        # Each row uses just one kernel row, never build a dense K x G
        # matrix of mostly-zero weights or multiply that matrix by H.
        idx = torch.tensor([v[0] for v in ko_indices], device=H_t.device, dtype=torch.long)
        weights = torch.nan_to_num(-mu_t[idx] / sd_t[idx], nan=0.0)
        result = H_t.index_select(0, idx)
        return result.mul_(weights[:, None]).mul_(sd_t[None, :]).nan_to_num_(nan=0.)
    n_genes = int(H_t.shape[0])
    weights = torch.zeros((len(ko_indices), n_genes), dtype=torch.float64,
                          device=H_t.device)
    for row, indices in enumerate(ko_indices):
        indices = torch.as_tensor(indices, dtype=torch.long, device=H_t.device)
        w = -mu_t[indices] / sd_t[indices]
        w = torch.nan_to_num(w, nan=0.0)
        weights[row].index_add_(0, indices, w)
    effect = (weights @ H_t) * sd_t[None, :]
    return torch.nan_to_num(effect, nan=0.0)


# ─── 4. Heat-kernel manifold alignment ─────────────────────────────────────

def _network_heat(network, t, device):
    """An isolated zero row AND column contribute only exp(-t) on the diagonal."""
    active = None
    if len(network) >= 8192:
        nz = np.flatnonzero(np.any(network, axis=0) | np.any(network, axis=1))
        if 0 < len(nz) < len(network):
            active = nz
    if len(network) >= 8192 and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    if active is None:
        mat = torch.tensor(network, dtype=torch.float64, device=device)
    else:
        mat = torch.tensor(network[np.ix_(active, active)], dtype=torch.float64, device=device)
    mat.fill_diagonal_(0.)
    _symmetrize_owned(mat)
    kernel = _heat_kernel_torch(mat, t, symmetric=False)
    del mat
    if active is None:
        return kernel
    full = torch.zeros(network.shape, dtype=torch.float64, device=device)
    full.fill_diagonal_(float(np.exp(-t)))
    idx = torch.tensor(active, device=device)
    for i in range(0, len(idx), 1024):
        rows = slice(i, i + 1024)
        full[idx[rows, None], idx[None, :]] = kernel[rows]
    return full


def hk_manifold_alignment(
    wt_network: _Matrix,
    counts: _Matrix,
    gKO: Optional[Any] = None,
    t: float = 10.0,
    H: Optional[_Matrix] = None,
    gene_names: Optional[Sequence[Any]] = None,
    return_tensor: bool = False,
):
    """Heat-kernel (hk) manifold alignment distances for knockouts.

    Port of R's ``hkManifoldAlignment``. The heat kernel of the WT network is
    computed once (``diag(WT) = 0`` first) and the knockout of each gene set is
    read from its rows: removing gene ``x`` lowers it by its mean expression
    and the change diffuses over the network::

        delta[g] = -mean(x) / sd(x) * H[x, g] * sd(g)

    The absolute value of the change plays the role of the manifold alignment
    distance. For the knocked-out genes themselves the distance is set to their
    mean log1p(CPM) expression (the amount they lose).

    Parameters
    ----------
    wt_network : array_like or pandas.DataFrame
        WT gene regulatory network, genes x genes, regulators as rows.
    counts : pandas.DataFrame or array_like
        Raw counts (genes x cells) of the WT cells; must contain the network
        genes.
    gKO : str, sequence or list of sequences, optional
        Genes (or gene sets) to knock out. ``None`` knocks out every network
        gene separately.
    t : float, default 10.0
        Diffusion time of the heat kernel (ignored when ``H`` is given).
    H : array_like, pandas.DataFrame or torch.Tensor, optional
        Pre-computed heat kernel of ``wt_network``, to reuse across calls.
        A torch tensor (e.g. ``heat_kernel(..., return_tensor=True)``) keeps
        the whole distance computation on the GPU; its rows/columns must
        follow the network gene order.
    gene_names : sequence, optional
        Gene names of the network rows/columns. Required when ``wt_network``
        is a plain array and ``counts`` is not a DataFrame with matching rows.
    return_tensor : bool, default False
        Return the float64 distance tensor on the device instead of a
        DataFrame.

    Returns
    -------
    pandas.DataFrame or torch.Tensor
        Distances (n_knockouts x n_genes); the DataFrame index is named by the
        knocked-out genes (joined with ``"+"``) and its columns by the network
        genes.
    """
    # --- network genes -----------------------------------------------------
    if isinstance(wt_network, pd.DataFrame):
        frame = wt_network
        if frame.shape[0] != frame.shape[1]:
            raise ValueError("'wt_network' must be a square matrix")
        names = list(frame.index)
        if list(frame.columns) != names:
            if len(frame.columns) == len(names) and set(frame.columns) == set(names):
                frame = frame.loc[names, names]
            else:
                raise ValueError(
                    "'wt_network' must have identical row and column names"
                )
        if gene_names is not None:
            genes = _as_gene_list(gene_names, "'gene_names'")
            if len(genes) != frame.shape[0]:
                raise ValueError(
                    "'gene_names' does not match the dimension of 'wt_network'"
                )
            if list(frame.index) != genes:
                if set(frame.index) != set(genes):
                    raise ValueError(
                        "'gene_names' must match the names of 'wt_network'"
                    )
                frame = frame.loc[genes, genes]
                names = list(frame.index)
        genes = names
        network = frame.to_numpy(dtype=np.float64)
    else:
        network = _as_float_matrix(wt_network, "wt_network")
        if network.shape[0] != network.shape[1]:
            raise ValueError("'wt_network' must be a square matrix")
        if gene_names is not None:
            genes = _as_gene_list(gene_names, "'gene_names'")
        elif isinstance(counts, pd.DataFrame):
            if len(counts.index) != network.shape[0]:
                raise ValueError(
                    "'gene_names' is required when 'wt_network' has no gene "
                    "names and 'counts' has a different number of genes"
                )
            genes = list(counts.index)
        else:
            raise ValueError(
                "'gene_names' is required when 'wt_network' has no gene names"
            )
        if len(genes) != network.shape[0]:
            raise ValueError(
                "'gene_names' does not match the dimension of 'wt_network'"
            )

    if network.shape[0] == 0:
        raise ValueError("'wt_network' must be a square matrix with at least one row")
    if H is None:
        t = _validate_t(t)
        if not np.all(np.isfinite(network)):
            raise ValueError("'wt_network' contains non-finite values")

    # --- knockouts ---------------------------------------------------------
    ko_sets = [[gene] for gene in genes] if gKO is None else _as_ko_sets(gKO)
    gene_position = {gene: index for index, gene in enumerate(genes)}
    missing = [
        gene for ko in ko_sets for gene in ko if gene not in gene_position
    ]
    if missing:
        raise ValueError(
            "The following genes are not present in the WT network: "
            + ", ".join(str(gene) for gene in _unique(missing))
        )

    # --- GPU path ----------------------------------------------------------
    device = _correlation_device()
    if device is not None:
        try:
            if torch.is_tensor(H):
                if H.ndim != 2 or H.shape[0] != H.shape[1]:
                    raise ValueError("'H' must be a square matrix")
                if H.shape[0] != len(genes):
                    raise ValueError(
                        "'H' has a different number of genes than the WT network"
                    )
                kernel_t = H.to(device=device, dtype=torch.float64)
            elif H is None:
                kernel_t = _network_heat(network, t, device)
            else:
                kernel_np, kernel_genes = _matrix_and_gene_names(H, genes)
                if list(kernel_genes) != list(genes):
                    if (len(kernel_genes) == len(genes)
                            and set(kernel_genes) == set(genes)):
                        order = [list(kernel_genes).index(g) for g in genes]
                        kernel_np = kernel_np[np.ix_(order, order)]
                    else:
                        raise ValueError(
                            "'H' must be the heat kernel of 'wt_network'"
                        )
                kernel_t = torch.tensor(kernel_np, dtype=torch.float64,
                                        device=device)

            _L_t, mu_t, sd_t, _lib_t = _log_cpm_gpu(counts, genes, device)
            ko_indices = [[gene_position[g] for g in ko] for ko in ko_sets]
            del _L_t, _lib_t
            distances_t = _kernel_effect_torch(kernel_t, mu_t, sd_t, ko_indices).abs_()
            rows = [i for i, ko in enumerate(ko_indices) for _ in ko]
            cols = [j for ko in ko_indices for j in ko]
            ri = torch.tensor(rows, dtype=torch.long, device=device)
            ci = torch.tensor(cols, dtype=torch.long, device=device)
            distances_t[ri, ci] = mu_t[ci]
            if return_tensor:
                return distances_t
            return pd.DataFrame(
                distances_t.detach().cpu().numpy(),
                index=_ko_names(ko_sets), columns=list(genes),
            )
        except (RuntimeError, NotImplementedError, MemoryError):
            pass  # fall back to the NumPy route below

    # --- heat kernel -------------------------------------------------------
    if H is None:
        # R: diag(WT) <- 0; H <- heatKernel(WT, t)
        network_free = network.copy()
        np.fill_diagonal(network_free, 0.0)
        kernel = heat_kernel(network_free, t=t)
    elif torch is not None and torch.is_tensor(H):
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("'H' must be a square matrix")
        if H.shape[0] != len(genes):
            raise ValueError(
                "'H' has a different number of genes than the WT network"
            )
        kernel = H.detach().cpu().numpy()
        kernel_genes = list(genes)
    else:
        kernel, kernel_genes = _matrix_and_gene_names(H, genes)
        if list(kernel_genes) != list(genes):
            if (
                len(kernel_genes) == len(genes)
                and set(kernel_genes) == set(genes)
            ):
                order = [list(kernel_genes).index(gene) for gene in genes]
                kernel = kernel[np.ix_(order, order)]
            else:
                raise ValueError("'H' must be the heat kernel of 'wt_network'")

    # --- distances ---------------------------------------------------------
    stats = log_cpm(counts, genes, return_L=False)
    distances = np.abs(kernel_effect(kernel, stats, ko_sets))
    distances = np.where(np.isnan(distances), 0.0, distances)
    # R: D[i, gKO[[i]]] <- S$mu[gKO[[i]]]
    mu = np.asarray(stats["mu"], dtype=np.float64)
    stats_position = {
        gene: index for index, gene in enumerate(stats["genes"])
    }
    n_ko = len(ko_sets)
    ko_mask = np.zeros((n_ko, distances.shape[1]), dtype=bool)
    ko_values = np.zeros((n_ko, distances.shape[1]), dtype=np.float64)
    for row, ko in enumerate(ko_sets):
        for gene in ko:
            column = gene_position[gene]
            ko_mask[row, column] = True
            ko_values[row, column] = mu[stats_position[gene]]
    distances = np.where(ko_mask, ko_values, distances)

    if return_tensor and torch is not None:
        return torch.tensor(distances, dtype=torch.float64, device=DEVICE)
    return pd.DataFrame(
        distances, index=_ko_names(ko_sets), columns=list(genes)
    )


# ─── 5. Knockout direction ─────────────────────────────────────────────────

#: Genes per block when forming the correlation matrix on the GPU.  The
#: normalised expression matrix lives on the device once per call; only the
#: rows of the ``(n_genes x n_genes)`` result are formed -- and copied back to
#: the host -- in blocks, so the extra device memory stays at
#: ``block * n_genes`` instead of a second gene-gene matrix.
_GPU_CORR_BLOCK_GENES = 2000


def _correlation_device() -> Optional[torch.device]:
    """Device used for the GPU correlation kernel, or ``None`` for numpy.

    Returns :data:`DEVICE` when it is a CUDA device that can run ``float64``
    kernels, otherwise ``None`` (no CUDA, ``VIRT_KNOCK_DEVICE=cpu``, or a
    device without float64 support).  Tests monkeypatch this to force the
    reference numpy implementation.
    """
    if DEVICE.type != "cuda":
        return None
    try:
        # Probe a real float64 kernel launch: some devices/drivers expose
        # CUDA but cannot run double-precision work.
        probe = torch.ones((2,), dtype=torch.float64, device=DEVICE)
        result = float((probe @ probe).item())
    except (RuntimeError, TypeError, NotImplementedError, AssertionError):
        return None
    return DEVICE if np.isfinite(result) else None


def _pearson_correlation_numpy(matrix: np.ndarray) -> np.ndarray:
    """Reference ``np.corrcoef`` implementation with NA (NaN) set to zero."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        correlation = np.corrcoef(matrix)
    correlation = np.atleast_2d(correlation)
    # R: R[is.na(R)] <- 0
    return np.where(np.isnan(correlation), 0.0, correlation)


def _pearson_correlation_gpu(
    matrix: np.ndarray,
    block_genes: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Gene-gene Pearson correlation matrix computed on the GPU.

    Matches R's ``cor(t(L))``: genes are centred over cells, divided by their
    sample standard deviation (``ddof=1``) and the correlation is
    ``Z @ Z.T / (n_cells - 1)``.  A gene with zero (or non-finite) standard
    deviation has undefined correlations, which R reports as ``NA`` and
    :func:`_pearson_correlation` turns into zero; such rows and columns are
    zeroed here.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``genes x cells`` float64 expression matrix (log1p(CPM)).
    block_genes : int, optional
        Genes per block of the result.  Defaults to
        :data:`_GPU_CORR_BLOCK_GENES`, read at call time so tests can shrink
        it.
    device : torch.device, optional
        CUDA device to use.  Defaults to :func:`_correlation_device`.

    Returns
    -------
    numpy.ndarray
        ``(n_genes, n_genes)`` float64 correlation matrix on the host.
    """
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("'expression' must be a 2-D matrix")
    n_genes, n_cells = matrix.shape
    if n_genes == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n_cells < 2:
        # R's cor() needs at least two observations per gene: NA -> 0.
        return np.zeros((n_genes, n_genes), dtype=np.float64)

    if device is None:
        device = _correlation_device()
        if device is None:
            raise RuntimeError("the GPU correlation kernel requires a CUDA device")
    else:
        device = torch.device(device)
    if block_genes is None:
        block_genes = _GPU_CORR_BLOCK_GENES
    block_genes = max(1, int(block_genes))
    denominator = float(n_cells - 1)

    # One host -> device copy per call; the CPU matrix is left untouched.
    x = torch.tensor(matrix, dtype=torch.float64, device=device)
    try:
        # Pass 1: centre every gene in place and record its sum of squares.
        sumsq = torch.empty(n_genes, dtype=torch.float64, device=device)
        for start in range(0, n_genes, block_genes):
            stop = min(start + block_genes, n_genes)
            rows = x[start:stop]
            rows.sub_(rows.mean(dim=1, keepdim=True))
            sumsq[start:stop] = torch.einsum("ij,ij->i", rows, rows)
        sd = torch.sqrt(sumsq / denominator)
        invalid = ~torch.isfinite(sd) | (sd == 0.0)
        safe_sd = torch.where(invalid, torch.ones_like(sd), sd)

        # Pass 2: normalise every gene in place.  It has to finish before the
        # matmul because the transposed operand below is a view of ``x``.
        for start in range(0, n_genes, block_genes):
            stop = min(start + block_genes, n_genes)
            rows = x[start:stop].div_(safe_sd[start:stop].unsqueeze(1))
            rows[invalid[start:stop]] = 0.0

        # Pass 3: form the result gene block by block.
        transposed = x.transpose(0, 1)  # n_cells x n_genes view
        out = np.empty((n_genes, n_genes), dtype=np.float64)
        for start in range(0, n_genes, block_genes):
            stop = min(start + block_genes, n_genes)
            correlation = x[start:stop] @ transposed
            correlation.div_(denominator)
            out[start:stop] = correlation.cpu().numpy()
        return out
    finally:
        # Release the device copy of the expression matrix promptly.
        del x


def _pearson_correlation(expression: np.ndarray) -> np.ndarray:
    """Gene-gene Pearson correlation matrix, NA (NaN) entries set to zero.

    Runs on the GPU in ``float64`` when available (see
    :func:`_correlation_device`) and falls back to
    :func:`_pearson_correlation_numpy` otherwise.
    """
    matrix = np.asarray(expression, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("'expression' must be a 2-D matrix")
    if matrix.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    device = _correlation_device()
    if device is not None:
        try:
            return _pearson_correlation_gpu(matrix, device=device)
        except (RuntimeError, NotImplementedError, AssertionError, MemoryError):
            # e.g. the device ran out of memory: use the numpy reference.
            pass
    return _pearson_correlation_numpy(matrix)


def _log_cpm_gpu(
    counts: _Matrix,
    gene_names: Sequence[Any],
    device: "torch.device",
):
    """log1p(CPM) matrix and per-gene mean/sd, computed on the device.

    Only the requested gene rows are densified on the host; library sizes are
    computed over all genes of ``counts``, as R's ``.logCPM`` does.
    """
    if isinstance(counts, pd.DataFrame):
        all_genes = list(counts.index)
        position = {}
        for index, name in enumerate(all_genes):
            position.setdefault(name, index)
        rows = [position[g] for g in gene_names]
        subset = counts.iloc[rows, :].to_numpy(dtype=np.float64)
        lib_size = np.asarray(counts.sum(axis=0),
                              dtype=np.float64).reshape(-1)
    else:
        matrix = _as_float_matrix(counts, "counts")
        try:
            rows = np.asarray([int(g) for g in gene_names], dtype=int)
        except (TypeError, ValueError):
            raise ValueError(
                "'genes' must be row indices when 'counts' has no gene names"
            ) from None
        subset = np.ascontiguousarray(matrix[rows, :], dtype=np.float64)
        lib_size = np.asarray(matrix.sum(axis=0), dtype=np.float64).reshape(-1)

    sub_t = torch.tensor(subset, dtype=torch.float64, device=device)
    lib_t = torch.tensor(lib_size, dtype=torch.float64, device=device)
    L = sub_t.div_(lib_t[None, :]).mul_(1e6).log1p_()
    mu = L.mean(dim=1)
    centred = L - mu[:, None]
    sd = torch.sqrt((centred * centred).mean(dim=1))
    sd = torch.where(sd == 0.0,
                     torch.full_like(sd, float("nan")), sd)
    return L, mu, sd, lib_t


def _dual_direction(x, mu, sd, indices, t):
    """Evaluate the same spectral function via the smaller cell Gram matrix.

    With C = XX' / m and G = X'X / m, f(C) = f(0)I + X h(G) X' / m,
    h(z) = (f(z) - f(0))/z. Keep every mode and use h(0) = f'(0).
    Only requested rows are reconstructed.
    """
    m = x.shape[1] - 1
    gram = (x.T @ x).div_(m)
    _symmetrize_owned(gram)
    buf = gram.T
    vals = torch.empty(len(buf), device=x.device, dtype=x.dtype)
    vals, vec = torch.linalg.eigh(buf, out=(vals, buf))
    largest = vals[-1]
    if not bool(torch.isfinite(largest)) or float(largest) <= 0:
        raise ValueError("The largest eigenvalue of 'X' must be positive")
    z = t * (vals / largest)
    base = float(np.exp(-t))
    h = torch.where(vals == 0, base * t / largest,
                    torch.exp(z - t) * (-torch.expm1(-z)) / vals)
    idx = torch.tensor([i for group in indices for i in group],
                       device=x.device, dtype=torch.long)
    projected = (x.index_select(0, idx) @ vec) * (h / m)
    rows = (projected @ vec.T) @ x.T
    rows[torch.arange(len(idx), device=x.device), idx] += base
    weights = torch.nan_to_num(-mu[idx] / sd[idx], nan=0.)
    rows.mul_(weights[:, None])
    if len(indices) != len(idx):
        rows = torch.stack([part.sum(0) for part in rows.split([len(v) for v in indices])])
    return rows.mul_(sd[None, :]).nan_to_num_(nan=0.)


def _direction_gpu(
    counts: _Matrix,
    gene_names: Sequence[Any],
    ko_sets: Sequence[Sequence[Any]],
    t: float,
    regress_lib_size: bool,
) -> Optional[np.ndarray]:
    """Whole direction kernel on the GPU (log-CPM, correlation, heat kernel).

    Returns ``None`` when no CUDA device with float64 support is available;
    callers then use the NumPy route.
    """
    device = _correlation_device()
    if device is None:
        return None

    L, mu, sd, lib_t = _log_cpm_gpu(counts, gene_names, device)
    centred = L.sub_(mu[:, None])
    n_cells = int(L.shape[1])
    if regress_lib_size and n_cells > 0:
        if bool((lib_t <= 0).any()) or not bool(torch.isfinite(lib_t).all()):
            raise ValueError(
                "cannot regress library size: 'lib_size' contains zeros or "
                "non-finite values"
            )
        if n_cells > 1:
            ll = torch.log(lib_t)
            ll = ll - ll.mean()
            denominator = (ll * ll).sum()
            if not bool(torch.isfinite(denominator)):
                raise ValueError(
                    "cannot regress library size: 'lib_size' contains zeros or "
                    "non-finite values"
                )
            if float(denominator) > 0.0:
                beta = (centred @ ll) / denominator
                centred = centred - beta[:, None] * ll[None, :]

    if n_cells < 2:
        correlation = torch.zeros((L.shape[0], L.shape[0]),
                                  dtype=torch.float64, device=device)
    else:
        x = centred
        sumsq = (x * x).sum(dim=1)
        sd_corr = torch.sqrt(sumsq / (n_cells - 1))
        invalid = ~torch.isfinite(sd_corr) | (sd_corr == 0.0)
        safe = torch.where(invalid, torch.ones_like(sd_corr), sd_corr)
        x.div_(safe[:, None])
        x[invalid] = 0.0
        if len(x) >= 4096 and n_cells <= .7 * len(x) and sum(map(len, ko_sets)) <= 1024:
            position = {gene: i for i, gene in enumerate(gene_names)}
            groups = [[position[g] for g in ko] for ko in ko_sets]
            return _dual_direction(x, mu, sd, groups, t).cpu().numpy()
        correlation = (x @ x.T).div_(n_cells - 1)
        del x

    del L, centred
    _symmetrize_owned(correlation)
    kernel = _heat_kernel_torch(correlation, t=t, symmetric=False)
    del correlation
    gene_position = {gene: index for index, gene in enumerate(gene_names)}
    ko_indices = [[gene_position[g] for g in ko] for ko in ko_sets]
    effect = _kernel_effect_torch(kernel, mu, sd, ko_indices)
    result = effect.detach().cpu().numpy()
    del mu, sd, lib_t, kernel, effect
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def knockout_direction(
    counts: _Matrix,
    gKO: Any,
    genes: Optional[Sequence[Any]] = None,
    t: float = 5.0,
    regress_lib_size: bool = False,
) -> pd.DataFrame:
    """Predicted direction of every gene after an in-silico knockout.

    Port of R's ``knockoutDirection``: the heat kernel of the gene-gene Pearson
    correlation matrix of log1p(CPM) expression is diffused from the
    knocked-out gene(s),::

        s[g] = -sum_x mean(x) / sd(x) * H[x, g] * sd(g)

    Positive ``s[g]`` predicts gene ``g`` goes up, negative predicts it goes
    down. With ``regress_lib_size=True`` log library size is regressed out of
    each gene before the correlations, removing the sequencing-depth axis
    (in single-cell data the depth axis often makes nearly all genes correlate
    positively, so almost every gene is predicted down).

    Parameters
    ----------
    counts : pandas.DataFrame or array_like
        Raw counts (genes x cells) of the WT cells.
    gKO : str, sequence or list of sequences
        Genes (or gene sets) to knock out, as in :func:`hk_manifold_alignment`.
    genes : sequence, optional
        Genes to score. Defaults to all genes of ``counts``.
    t : float, default 5.0
        Diffusion time of the heat kernel.
    regress_lib_size : bool, default False
        Regress out log library size before computing the gene-gene
        correlations.

    Returns
    -------
    pandas.DataFrame
        Direction scores (n_knockouts x n_genes); positive = predicted up,
        negative = predicted down. Index named by the knocked-out genes
        (joined with ``"+"``), columns named by ``genes``.
    """
    t = _validate_t(t)
    if genes is None:
        if isinstance(counts, pd.DataFrame):
            genes = list(counts.index)
        else:
            raise ValueError(
                "'genes' is required when 'counts' does not provide gene names"
            )
    else:
        genes = _as_gene_list(genes)

    ko_sets = _as_ko_sets(gKO)
    gene_set = set(genes)
    missing = [gene for ko in ko_sets for gene in ko if gene not in gene_set]
    if missing:
        raise ValueError(
            "The following genes are not present in 'genes': "
            + ", ".join(str(gene) for gene in _unique(missing))
        )

    # Whole kernel on the GPU when possible: log1p(CPM) -> optional
    # library-size regression -> correlation -> heat kernel -> effect.
    if _correlation_device() is not None:
        try:
            effect = _direction_gpu(counts, genes, ko_sets, t, regress_lib_size)
            if effect is not None:
                return pd.DataFrame(
                    effect, index=_ko_names(ko_sets), columns=list(genes)
                )
        except (RuntimeError, NotImplementedError, MemoryError):
            pass  # fall back to the NumPy route below

    stats = log_cpm(counts, genes)
    if regress_lib_size:
        expression = _regress_lib_size_impl(stats)
    else:
        expression = stats["L"]

    correlation = _pearson_correlation(expression)
    kernel = heat_kernel(correlation, t=t)
    effect = kernel_effect(kernel, stats, ko_sets)
    return pd.DataFrame(
        effect, index=_ko_names(ko_sets), columns=list(genes)
    )
