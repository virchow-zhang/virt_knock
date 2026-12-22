"""CANDECOMP/PARAFAC (CP) tensor decomposition for virt_knock.

Reference
---------
Port of the tensor-denoising step of scTenifoldKnk 2.0.0
(``_recon/scTenifoldKnk/R/scTenifoldKnk.R``, step 4 "Tensor decomposition",
``td_K = 3``, ``td_maxIter = 1000``, ``td_maxError = 1e-5``,
``td_nDecimal = 3``), which delegates to scTenifoldNet's
``tensorDecomposition()`` (``_recon/scTenifoldNet/R/tensorDecomposition.R``).
That function stacks the bootstrap gene-regulatory networks into a
``(gene, gene, network)`` tensor, runs rTensor's
``cpDecomposition(K = td_K, max_iter = td_maxIter, tol = td_maxError)``,
averages the reconstructed networks over the 3rd tensor mode, divides the
average by its largest absolute value, rounds to ``nDecimal`` decimals and
returns the denoised (weight-averaged) gene network.

Algorithm
---------
:func:`tensor_decompose_cp` implements CP-ALS directly with PyTorch.  Given
the tensor ``T`` of shape ``(g, g, n)`` (``g`` genes, ``n`` bootstrap
networks), the rank-``k`` CP model is

    T[i, j, t] ~= sum_r A[i, r] * B[j, r] * (lambda[r] * C[t, r])

with ``A``/``B`` kept at unit column norm and the component weights
``lambda`` carried by the third factor ``C``.  A full ALS sweep updates

    M1[i, r] = sum_{j,t} T[i,j,t] * B[j,r] * C[t,r]
    A = M1 @ pinv((B^T B) * (C^T C))          # * Hadamard product
    M2[j, r] = sum_{i,t} T[i,j,t] * A[i,r] * C[t,r]
    B = M2 @ pinv((A^T A) * (C^T C))
    M3[t, r] = sum_{i,j} T[i,j,t] * A[i,r] * B[j,r]
    C = M3 @ pinv((A^T A) * (B^T B))

followed by column normalisation of ``A``/``B`` (their norms are absorbed
into ``C``) and a final ``lambda = ||C[:, r]||`` split.  The factors are
initialised from ``numpy.random.default_rng(random_state).random`` so the
result is deterministic given ``random_state``.

Each iteration costs ``O(n * g^2 * k)`` and only loops over the small
network dimension (contiguous ``T[t]`` slices): the full reconstruction is
never materialised.  The relative fit

    fit = 1 - ||T - T_hat||_F / ||T||_F

is evaluated from the small ``n x k`` matrix ``M3`` and ``k x k`` Gram
matrices via ``<T, T_hat>`` and ``||T_hat||^2``, so convergence monitoring is
free.  Iteration stops when the fit improvement drops below ``tol`` or after
``max_iter`` sweeps.  Memory is dominated by the tensor itself (``g**2 * n``
items: float64 on CPU and CUDA), the same asymptotic footprint as R's
dense array.

R parity
--------
The numerical result is **not bit-identical to R** and is not expected to be.
rTensor's ``cpDecomposition`` starts from its own random initialisation
seeded by R's RNG, so its output depends on R's RNG state; CP-ALS itself is
only unique up to factor permutation/scale/sign and can settle in different
local optima from different starts.  The deterministic ``random_state`` here
therefore guarantees reproducibility of *this* implementation, not equality
with a given R run: compare the rank-``k`` reconstructions (or the final
averaged, rescaled, rounded network) rather than the raw factors.  For a
tensor that is exactly rank-``k`` both implementations recover the same
averaged network to numerical precision.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ._device import DEVICE

__all__ = ["DEVICE", "tensor_decompose_cp"]

_Matrix = Union[np.ndarray, pd.DataFrame]
_Networks = Sequence[_Matrix]


# ─── Validation helpers ─────────────────────────────────────────────────────

def _log(message: str) -> None:
    """Print a timestamped progress line (same layout as ``core._tlog``)."""
    print(f"  [{time.strftime('%H:%M:%S')}] {message}")


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"'{name}' must be an integer >= {minimum}, got {value!r}"
        )
    result = int(value)
    if result < minimum:
        raise ValueError(
            f"'{name}' must be an integer >= {minimum}, got {result}"
        )
    return result


def _check_float(value: object, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"'{name}' must be a single number >= {minimum}")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(
            f"'{name}' must be a single number >= {minimum}, got {value!r}"
        ) from None
    if not np.isfinite(result) or result < minimum:
        raise ValueError(
            f"'{name}' must be a finite number >= {minimum}, got {result}"
        )
    return result


def _check_networks(networks: object) -> Tuple[List[np.ndarray], int, int]:
    """Validate ``networks`` and return ``(matrices, n_genes, n_networks)``."""
    if networks is None:
        raise ValueError("'networks' must be a non-empty sequence of square matrices")
    if isinstance(networks, (pd.DataFrame, pd.Series)):
        raise ValueError(
            "'networks' must be a sequence of square matrices, not a single "
            "DataFrame/Series"
        )
    if isinstance(networks, np.ndarray):
        if networks.ndim == 2:
            raise ValueError(
                "'networks' must be a sequence (e.g. a list) of square "
                "matrices; got a single 2-D array"
            )
        if networks.ndim != 3:
            raise ValueError(
                "'networks' must be a sequence of 2-D square matrices; got an "
                f"array with {networks.ndim} dimensions"
            )
    try:
        sequence = list(networks)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(
            "'networks' must be a non-empty sequence of square matrices"
        ) from None
    if not sequence:
        raise ValueError("'networks' must contain at least one network")

    from scipy.sparse import isspmatrix_csr
    matrices: List[np.ndarray] = []
    shape: Optional[Tuple[int, int]] = None
    for index, network in enumerate(sequence):
        if isspmatrix_csr(network):
            array = network
        elif isinstance(network, pd.DataFrame):
            array = network.to_numpy()
        else:
            try:
                array = np.asarray(network)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"network {index} could not be converted to a numeric array: {exc}"
                ) from exc
        if array.ndim != 2:
            raise ValueError(
                f"network {index} must be a 2-D square matrix, got "
                f"{array.ndim} dimension(s)"
            )
        if array.shape[0] != array.shape[1]:
            raise ValueError(
                f"network {index} must be square, got shape {array.shape}"
            )
        if array.shape[0] == 0:
            raise ValueError(f"network {index} must be non-empty")
        if np.issubdtype(array.dtype, np.complexfloating) or not np.issubdtype(array.dtype, np.number):
            raise ValueError(
                f"network {index} must contain real numeric values, got dtype "
                f"{array.dtype}"
            )
        if shape is None:
            shape = array.shape
        elif array.shape != shape:
            raise ValueError(
                "all networks must have the same shape; network "
                f"{index} has shape {array.shape}, expected {shape}"
            )
        matrices.append(array)
    assert shape is not None
    return matrices, shape[0], len(matrices)


def _check_gene_names(gene_names: object, n_genes: int) -> List[object]:
    if gene_names is None:
        return list(range(n_genes))
    if isinstance(gene_names, (str, bytes)):
        raise ValueError(
            "'gene_names' must be a sequence of gene names with one entry per gene"
        )
    if isinstance(gene_names, (pd.Index, pd.Series)):
        names = list(gene_names)
    elif isinstance(gene_names, np.ndarray):
        if gene_names.ndim != 1:
            raise ValueError("'gene_names' must be a 1-D sequence of gene names")
        names = gene_names.tolist()
    elif isinstance(gene_names, (list, tuple)):
        names = list(gene_names)
    else:
        raise ValueError(
            "'gene_names' must be a sequence of gene names with one entry per gene"
        )
    if len(names) != n_genes:
        raise ValueError(
            f"'gene_names' has {len(names)} entries but the networks have "
            f"{n_genes} genes"
        )
    if len(set(names)) != len(names):
        raise ValueError("'gene_names' must not contain duplicates")
    return names


def _check_random_state(random_state: object) -> np.random.Generator:
    try:
        return np.random.default_rng(random_state)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "'random_state' must be None, an integer seed, or a "
            f"numpy.random.Generator; got {random_state!r}"
        ) from exc


def _resolve_device(device: object) -> torch.device:
    if device is None:
        return DEVICE
    if isinstance(device, torch.device):
        return device
    try:
        return torch.device(device)  # type: ignore[arg-type]
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(
            "'device' must be a torch.device or a device string such as "
            f"'cpu'/'cuda'; got {device!r}"
        ) from exc


# ─── ALS helpers ────────────────────────────────────────────────────────────

def _normalize_columns(factor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rescale ``factor`` to unit column norm, returning the column norms."""
    norms = torch.linalg.vector_norm(factor, dim=0)
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    return factor / safe, norms


def _relative_fit(
    m3: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    lam: torch.Tensor,
    t_norm_sq: float,
) -> float:
    """Compute ``1 - ||T - T_hat||_F / ||T||_F`` without forming ``T_hat``.

    ``m3[t, r] = sum_{i,j} T[i,j,t] A[i,r] B[j,r]`` is the contraction that
    produced the last ``C`` update, so it is reused for ``<T, T_hat>``.
    """
    inner = torch.sum(m3 * (lam.unsqueeze(0) * c))
    gram_a = a.T @ a
    gram_b = b.T @ b
    gram_c = c.T @ c
    weights = lam.unsqueeze(0) * lam.unsqueeze(1)
    that_norm_sq = torch.sum((gram_a * gram_b * gram_c) * weights)
    residual_sq = t_norm_sq - 2.0 * inner + that_norm_sq
    residual_sq = torch.clamp(residual_sq, min=0.0)
    if t_norm_sq <= 0.0:  # pragma: no cover - handled by the zero-tensor shortcut
        return 1.0
    fit = 1.0 - float(torch.sqrt(residual_sq / t_norm_sq))
    return min(1.0, max(0.0, fit))


# ─── Public API ─────────────────────────────────────────────────────────────

class _StreamedSlices:
    """Last resort for dense networks that exceed the device budget."""
    def __init__(self, matrices, device, transpose=False):
        self.matrices, self.device, self.transpose = matrices, device, transpose

    def __getitem__(self, index):
        matrix = self.matrices[index]
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        x = torch.as_tensor(matrix, dtype=torch.float64, device=self.device)
        return x.T if self.transpose else x


def _cp_storage(matrices, device, budget=None):
    """Keep FP64, choosing dense, exact CSR pairs or one slice at a time."""
    n = len(matrices)
    g = matrices[0].shape[0]
    size = n * g * g * 8
    if budget is None:
        budget = size
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            budget = int(.68 * min(total, free + cached))
    if size <= budget and not any(hasattr(x, "nnz") for x in matrices):
        data = torch.empty((n, g, g), dtype=torch.float64, device=device)
        for i, x in enumerate(matrices):
            a = np.asarray(x, dtype=np.float64)
            data[i].copy_(torch.from_numpy(a if a.flags.writeable else a.copy()))
        return data, data.transpose(1, 2), float(torch.linalg.vector_norm(data)) ** 2

    from scipy.sparse import csr_matrix
    nnz = sum(a.nnz if hasattr(a, "nnz") else np.count_nonzero(a) for a in matrices)
    if 24 * nnz + 8 * n * (g + 1) <= budget and g*g < 2**31:
        def upload(m):
            return torch.sparse_csr_tensor(
                torch.from_numpy(m.indptr), torch.from_numpy(m.indices),
                torch.from_numpy(m.data), size=m.shape, device=device,
                dtype=torch.float64, check_invariants=True)
        direct, reverse = [], []
        norm_sq = 0.
        for x in matrices:
            m = csr_matrix(x, dtype=np.float64)
            direct.append(upload(m))
            reverse.append(upload(m.T.tocsr()))
            norm_sq += float(torch.linalg.vector_norm(direct[-1].values())) ** 2
        return direct, reverse, norm_sq
    direct = _StreamedSlices(matrices, device)
    reverse = _StreamedSlices(matrices, device, True)
    norm_sq = sum(float(torch.linalg.vector_norm(direct[i])) ** 2 for i in range(n))
    return direct, reverse, norm_sq


def tensor_decompose_cp(
    networks: _Networks,
    gene_names: Optional[Sequence[object]] = None,
    k: int = 3,
    max_iter: int = 1000,
    tol: float = 1e-5,
    n_decimal: int = 3,
    random_state: Optional[Union[int, np.random.Generator]] = 42,
    verbose: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> pd.DataFrame:
    """Denoise bootstrap networks with a rank-``k`` CP tensor decomposition.

    This is the Python/PyTorch counterpart of scTenifoldNet's
    ``tensorDecomposition()`` used by scTenifoldKnk 2.0 (see the module
    docstring for the R reference and the non-identical-to-R caveat).

    Parameters
    ----------
    networks : sequence of array-like
        ``n`` bootstrap gene-gene networks, each a square ``g x g`` matrix
        (numpy arrays, or DataFrames whose values are used as-is; gene
        alignment across networks is the caller's responsibility).
    gene_names : sequence, optional
        Gene names for the returned DataFrame (length ``g``).  Defaults to
        ``range(g)``.
    k : int
        CP rank (number of rank-one components), ``>= 1``.  scTenifoldKnk
        uses ``td_K = 3``.
    max_iter : int
        Maximum number of ALS sweeps, ``>= 1``.  Default 1000.
    tol : float
        Stop when the relative-fit improvement between two sweeps is below
        this value (``>= 0``).  Default ``1e-5``.
    n_decimal : int
        Number of decimals the averaged network is rounded to, ``>= 0``.
        Default 3.
    random_state : int or numpy.random.Generator, optional
        Seed for the deterministic factor initialisation.  Default 42.
    verbose : bool
        Print progress lines.  Default True.
    device : str or torch.device, optional
        Torch device; defaults to :data:`DEVICE` (CUDA when available).
        Float64 is used on both CPU and CUDA.

    Returns
    -------
    pandas.DataFrame
        The CP-reconstructed networks averaged over the ``n`` networks,
        divided by ``max(abs())`` and rounded to ``n_decimal`` decimals,
        indexed and columned by ``gene_names``.  ``df.attrs["cp_fit"]`` holds
        the final relative fit (``0..1``) and ``df.attrs["cp_norm_percent"]``
        is ``100 * fit`` (rTensor's ``norm_percent``); ``df.attrs`` also
        records ``cp_rank`` and ``cp_iterations``.

    Raises
    ------
    ValueError
        If ``networks`` is empty/non-square/ragged, ``gene_names`` has the
        wrong length, or ``k``/``max_iter``/``tol``/``n_decimal``/``device``
        are invalid.
    """
    # ── Argument validation ────────────────────────────────────────────────
    matrices, n_genes, n_networks = _check_networks(networks)
    names = _check_gene_names(gene_names, n_genes)
    k = _check_int(k, "k", 1)
    max_iter = _check_int(max_iter, "max_iter", 1)
    tol = _check_float(tol, "tol", 0.0)
    n_decimal = _check_int(n_decimal, "n_decimal", 0)
    rng = _check_random_state(random_state)
    target_device = _resolve_device(device)
    dtype = torch.float64

    # All storage backends expose the same per-network FP64 products.
    tensor, transposed, tensor_norm_sq = _cp_storage(matrices, target_device)
    del matrices

    # Zero tensor: the rank-k reconstruction is exactly zero, fit = 1.
    if tensor_norm_sq == 0.0:
        if verbose:
            _log(
                f"CP decomposition: tensor is all-zero; returning zeros "
                f"(K={k}, {n_genes} genes x {n_networks} networks)"
            )
        average = np.zeros((n_genes, n_genes), dtype=np.float64)
        frame = pd.DataFrame(average, index=names, columns=names)
        frame.attrs["cp_fit"] = 1.0
        frame.attrs["cp_norm_percent"] = 100.0
        frame.attrs["cp_rank"] = int(k)
        frame.attrs["cp_iterations"] = 0
        return frame

    if verbose:
        _log(
            f"CP decomposition: tensor {n_genes} x {n_genes} x "
            f"{n_networks} (K={k}, max_iter={max_iter}, tol={tol:g})"
        )

    # ── Deterministic random initialisation ────────────────────────────────
    initial = [
        rng.random((n_genes, k), dtype=np.float64),
        rng.random((n_genes, k), dtype=np.float64),
        rng.random((n_networks, k), dtype=np.float64),
    ]
    a, b, c = (
        torch.as_tensor(block, dtype=dtype, device=target_device).clone()
        for block in initial
    )
    del initial

    # ── CP-ALS sweeps ──────────────────────────────────────────────────────
    fit = 0.0
    previous_fit = -np.inf
    iterations = 0
    progress_every = max(1, max_iter // 10)
    started = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        # Update A: M1[i,r] = sum_{j,t} T[i,j,t] B[j,r] C[t,r]
        m1 = torch.zeros((n_genes, k), dtype=dtype, device=target_device)
        for t in range(n_networks):
            m1.addcmul_(tensor[t] @ b, c[t].unsqueeze(0))
        a = m1 @ torch.linalg.pinv((b.T @ b) * (c.T @ c))
        a, column_norms = _normalize_columns(a)
        c = c * column_norms

        # Update B: M2[j,r] = sum_{i,t} T[i,j,t] A[i,r] C[t,r]
        m2 = torch.zeros((n_genes, k), dtype=dtype, device=target_device)
        for t in range(n_networks):
            m2.addcmul_(transposed[t] @ a, c[t].unsqueeze(0))
        b = m2 @ torch.linalg.pinv((a.T @ a) * (c.T @ c))
        b, column_norms = _normalize_columns(b)
        c = c * column_norms

        # Update C: M3[t,r] = sum_{i,j} T[i,j,t] A[i,r] B[j,r]
        m3 = torch.zeros((n_networks, k), dtype=dtype, device=target_device)
        for t in range(n_networks):
            m3[t] = (a * (tensor[t] @ b)).sum(dim=0)
        c = m3 @ torch.linalg.pinv((a.T @ a) * (b.T @ b))
        lam = torch.linalg.vector_norm(c, dim=0)
        safe = torch.where(lam > 0, lam, torch.ones_like(lam))
        c = c / safe

        fit = _relative_fit(m3, a, b, c, lam, tensor_norm_sq)
        iterations = iteration
        if verbose and (
            iteration == 1
            or iteration == max_iter
            or iteration % progress_every == 0
        ):
            _log(
                f"  CP-ALS iter {iteration}/{max_iter}: fit={fit:.6f} "
                f"({100.0 * fit:.2f}%)"
            )
        if fit - previous_fit < tol:
            break
        previous_fit = fit

    # ── Averaged denoised network ──────────────────────────────────────────
    # (1/n) sum_t T_hat[:, :, t] = sum_r lambda_r A[:,r] B[:,r] mean(C[:,r]).
    # Assembled in float64 on the host for accurate rounding.
    a_host = a.detach().to("cpu", dtype=torch.float64).numpy()
    b_host = b.detach().to("cpu", dtype=torch.float64).numpy()
    c_host = c.detach().to("cpu", dtype=torch.float64).numpy()
    lam_host = lam.detach().to("cpu", dtype=torch.float64).numpy()
    weights = lam_host * c_host.mean(axis=0)
    average = (a_host * weights) @ b_host.T

    max_abs = float(np.max(np.abs(average))) if average.size else 0.0
    if max_abs > 0.0:
        average /= max_abs
    np.round(average, n_decimal, out=average)
    # Normalise IEEE negative zero so rounded output matches R's round().
    average[average == 0.0] = 0.0

    frame = pd.DataFrame(average, index=names, columns=names)
    frame.attrs["cp_fit"] = float(fit)
    frame.attrs["cp_norm_percent"] = float(100.0 * fit)
    frame.attrs["cp_rank"] = int(k)
    frame.attrs["cp_iterations"] = int(iterations)

    if verbose:
        elapsed = time.perf_counter() - started
        _log(
            f"CP decomposition complete (norm explained: "
            f"{100.0 * fit:.1f}%, {iterations} iteration(s), {elapsed:.2f}s)"
        )
    del tensor, transposed
    return frame
