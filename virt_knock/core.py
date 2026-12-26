"""
Core algorithm: scTenifoldKnk pipeline with CUDA acceleration.

This module implements the scTenifoldKnk 2.0 workflow:

1. quality control and CPM normalization
2. principal-component (PC) gene regulatory networks, one per cell subsample
3. CP decomposition (optional legacy mean without low-rank denoising)
4. virtual knockout: the rows of the knocked-out genes are set to zero
5. manifold alignment (``ma_method="manifold"``) or heat-kernel manifold
   alignment (``ma_method="heat"``, scTenifoldKnk >= 2.0)
6. differential regulation: Box-Cox / Z-scores / chi-square test, with an
   optional empirical null and predicted direction (scTenifoldKnk >= 2.0)

Reference
---------
Osorio, D., Zhong, Y., Li, G., Xu, Q., Yang, Y., Tian, Y., Chapkin, R. S.,
Huang, J. Z., & Cai, J. J. (2022). scTenifoldKnk: An efficient virtual
knockout tool for gene function predictions via single-cell gene regulatory
network perturbation. Patterns, 3(3), 100434.
"""

from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from scipy import stats

from ._device import DEVICE
from ._rng import make_stream

if TYPE_CHECKING:  # avoid import cycles at runtime
    from .perturbation import TranscriptomeWideResult

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

# ─── Global defaults ─────────────────────────────────────────────────────────

DTYPE = torch.float32

# PC network parameters
N_COMP = 3              # Principal components per gene regression
Q_THRESH = 0.9           # Quantile threshold for edge pruning (scTenifoldKnk default)
R_OVERSAMPLE = 10        # Oversampling for randomized SVD
R_SIZE = N_COMP + R_OVERSAMPLE
BATCH_SIZE = 64          # Genes per GPU batch

# Pipeline parameters
KO_METHOD = "default"    # "default" or "propagation"
STRICT_LAMBDA = 0.0
MA_DIM = 2

DEFAULT_RANDOM_SEED = 42

# ─── Utilities ───────────────────────────────────────────────────────────────

def _tlog(msg: str):
    print(f"  [{time.strftime('%H:%M:%S')}] {msg}")


def cal_fdr(p_vals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment (NA values pass through, as R)."""
    p_vals = np.asarray(p_vals, dtype=float)
    out = np.full(p_vals.shape, np.nan, dtype=float)
    finite = np.isfinite(p_vals)
    if not finite.any():
        return out
    p_finite = p_vals[finite]
    order = np.argsort(p_finite)
    ranked = p_finite[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted[adjusted > 1] = 1
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    out[finite] = restored
    return out


# ─── 1. Quality Control ─────────────────────────────────────────────────────

def run_qc(
    df: pd.DataFrame,
    min_lib_size: float = 1000,
    remove_outlier_cells: bool = True,
    max_mt_ratio: float = 0.1,
    min_percent: float = 0.05,
    min_exp_avg: float = 0.05,
    min_exp_sum: float = 25,
) -> pd.DataFrame:
    """Filter genes and cells by standard single-cell QC metrics.

    Follows ``scTenifoldNet::scQC``: library size, outlier cells (1.5 x IQR),
    mitochondrial-read ratio, detection rate, then low-expression genes.

    Parameters
    ----------
    df : pd.DataFrame
        genes × cells expression matrix.
    min_lib_size : float
        Minimum library size per cell.
    remove_outlier_cells : bool
        Remove cells whose library size falls outside 1.5 × IQR.
    max_mt_ratio : float or None
        Maximum fraction of mitochondrial reads per cell (genes whose symbol
        starts with ``MT-``, case-insensitive).  None disables the filter.
        A warning is printed when the matrix has no mitochondrial genes.
    min_percent : float
        Keep genes expressed in at least this fraction of cells.
    min_exp_avg : float
        Minimum mean expression (used when n_cells > 500).
    min_exp_sum : float
        Minimum sum expression (used when n_cells <= 500).

    Returns
    -------
    pd.DataFrame
        Filtered genes × cells matrix.
    """
    X = df.copy()
    X[X < 0] = 0

    lib_size = X.sum(axis=0)
    before = X.shape[1]
    X = X.loc[:, lib_size > min_lib_size]
    print(f"  Cells removed (lib size < {min_lib_size}): {before - X.shape[1]}")

    if remove_outlier_cells:
        lib_size = X.sum(axis=0)
        q1, q3 = lib_size.quantile([0.25, 0.75])
        iqr = q3 - q1
        before = X.shape[1]
        mask = (lib_size >= q1 - 1.5 * iqr) & (lib_size <= q3 + 1.5 * iqr)
        X = X.loc[:, mask]
        print(f"  Outlier cells removed: {before - X.shape[1]}")

    if max_mt_ratio is not None:
        mt_mask = X.index.astype(str).str.upper().str.startswith("MT-")
        if mt_mask.any():
            lib_size = X.sum(axis=0)
            mt_rate = X.loc[mt_mask].sum(axis=0) / lib_size
            before = X.shape[1]
            X = X.loc[:, mt_rate < max_mt_ratio]
            print(f"  Cells removed (MT ratio >= {max_mt_ratio}): "
                  f"{before - X.shape[1]}")
        else:
            print("  Note: no mitochondrial genes (MT-*) found; apoptosis "
                  "contamination cannot be filtered.")

    before = X.shape[0]
    X = X[(X != 0).mean(axis=1) > min_percent]
    print(f"  Genes removed (< {min_percent*100:.0f}% cells): {before - X.shape[0]}")

    before = X.shape[0]
    if X.shape[1] > 500:
        X = X.loc[X.mean(axis=1) >= min_exp_avg, :]
    else:
        X = X.loc[X.sum(axis=1) >= min_exp_sum, :]
    print(f"  Low-expression genes removed: {before - X.shape[0]}")

    return X


# ─── 1b. CPM normalization ──────────────────────────────────────────────────

def cpm_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Counts-per-million normalization (``scTenifoldNet::cpmNormalization``).

    Each cell is divided by its library size (sum over all genes) and
    multiplied by 1e6; no log transformation is applied.

    Parameters
    ----------
    df : pd.DataFrame
        genes x cells raw count matrix.

    Returns
    -------
    pd.DataFrame
        CPM-normalized matrix with the same shape and labels.
    """
    lib_size = df.sum(axis=0)
    if (lib_size <= 0).any():
        warnings.warn(
            f"{(lib_size <= 0).sum()} cell(s) have zero library size; "
            "their CPM values are undefined (NaN)."
        )
        lib_size = lib_size.replace(0, np.nan)
    return df.div(lib_size, axis=1) * 1e6


# ─── 2. PC Network Construction (CUDA) ──────────────────────────────────────

def _standardize(X_t: torch.Tensor) -> torch.Tensor:
    """(cells, genes) -> zero mean, unit variance."""
    if X_t.shape[0] <= 1:
        return torch.zeros_like(X_t)
    means = X_t.mean(dim=0, keepdim=True)
    stds = X_t.std(dim=0, keepdim=True)
    stds = torch.where(~torch.isfinite(stds) | (stds == 0), torch.ones_like(stds), stds)
    return (X_t - means) / stds


def _make_one_pc_network(
    data_np: np.ndarray,
    gene_names: np.ndarray,
    n_comp: int = N_COMP,
    q: float = Q_THRESH,
    scale_scores: bool = True,
    symmetric: bool = False,
    random_state: Optional[int] = DEFAULT_RANDOM_SEED,
    prior_network=None,
) -> np.ndarray:
    """Build a single PC network on GPU via batched randomized-SVD regression.

    For each gene k, regress y = X[:,k] on Xi = X[:, ~k] using a low-rank
    (n_comp) approximation obtained from randomized SVD.

    Optimisation: precompute XΩ once, then for each gene k the random
    projection of Xi is obtained via the rank-1 update
        Xi_omega_k = XΩ - outer(x_k, ω_row_k).
    """
    n_genes, n_cells = data_np.shape
    r = R_SIZE

    X = torch.from_numpy(data_np.T.astype(np.float32)).to(DEVICE)
    X_std = _standardize(X)

    gen = torch.Generator(device=DEVICE)
    if random_state is not None:
        gen.manual_seed(int(random_state) & 0xFFFFFFFFFFFFFFFF)
    else:
        gen.seed()
    omega = torch.randn(n_genes, r, generator=gen, device=DEVICE, dtype=DTYPE)
    X_omega = X_std @ omega

    A = torch.zeros(n_genes, n_genes, device=DEVICE, dtype=DTYPE)

    for batch_start in range(0, n_genes, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, n_genes)
        batch_idx = torch.arange(batch_start, batch_end, device=DEVICE)
        bs = len(batch_idx)

        X_cols = X_std[:, batch_idx]
        omega_rows = omega[batch_idx, :]
        Y = X_omega.unsqueeze(0) - torch.einsum("cb,br->bcr", X_cols, omega_rows)

        Q, _ = torch.linalg.qr(Y, mode="reduced")              # (bs, ncells, r)
        QT_f = Q.transpose(1, 2).reshape(-1, X_std.shape[0])   # (bs*r, ncells)
        M_f = QT_f @ X_std                                     # (bs*r, n_genes)
        M = M_f.reshape(bs, r, n_genes)                        # (bs, r, n_genes)

        for b in range(bs):
            k = batch_start + b
            mask = torch.ones(n_genes, dtype=torch.bool, device=DEVICE)
            mask[k] = False
            Mb_k = M[b][:, mask]                                # (r, n_genes-1)

            U_B, S_B, Vh_B = torch.linalg.svd(Mb_k, full_matrices=False)
            U_B, S_B, Vh_B = U_B[:, :n_comp], S_B[:n_comp], Vh_B[:n_comp, :]
            coef = Vh_B.T                                       # (n_genes-1, n_comp)

            score = Q[b] @ U_B * S_B.unsqueeze(0)               # (ncells, n_comp)
            nrm = (score ** 2).sum(dim=0)
            nrm[nrm == 0] = 1.0
            score = score / nrm.unsqueeze(0)

            y = X_std[:, k]
            betas = coef @ (score.T @ y)
            A[k, mask] = betas

        del Y, Q, M, M_f, QT_f, X_cols, omega_rows

    A_np = A.cpu().numpy()
    del A, X, X_std, X_omega, omega
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    if symmetric:
        A_np = (A_np + A_np.T) / 2

    if scale_scores:
        vmax = np.max(np.abs(A_np))
        if vmax > 0:
            A_np = A_np / vmax

    if prior_network is not None:
        from .prior import apply_prior_filter, parse_prior_edges

        prior_counts = (prior_network if isinstance(prior_network, np.ndarray)
                        and prior_network.shape == A_np.shape
                        else parse_prior_edges(prior_network, list(gene_names)))
        A_np = apply_prior_filter(A_np, q, prior_counts)
    elif 0 < q < 1:
        # R pcNet treats q <= 0 or q >= 1 as "do not filter"
        A_np[np.abs(A_np) < np.quantile(np.abs(A_np), q)] = 0
    np.fill_diagonal(A_np, 0)

    return A_np


def build_pc_networks(
    data_df: pd.DataFrame,
    n_nets: int = 10,
    n_samp_cells: Optional[int] = 500,
    n_comp: int = N_COMP,
    q: float = Q_THRESH,
    symmetric: bool = False,
    scale_scores: bool = True,
    random_state: Optional[Union[int, np.random.Generator]] = DEFAULT_RANDOM_SEED,
    replace: bool = True,
    method: str = "exact",
    prior_network=None,
    verbose: bool = True,
    *, rng_mode="r", _packed=False,
) -> List[np.ndarray]:
    """Build multiple PC networks with cell subsampling (bootstrap).

    Each network is built on a random subset of cells.  Set
    ``n_samp_cells=None`` to use all cells (single network recommended).

    Parameters
    ----------
    data_df : pd.DataFrame
        genes × cells expression matrix (post-QC, CPM-normalized).
    n_nets : int
        Number of bootstrap networks.
    n_samp_cells : int or None
        Cells per subsample.  None = all cells.
    n_comp : int
        PC components per gene regression.
    q : float
        Quantile threshold for edge pruning (0 or 1 disables filtering).
    symmetric : bool
        Force symmetric adjacency.
    scale_scores : bool
        Normalise by max absolute weight.
    random_state : int, numpy.random.Generator or None
        Seed or generator for reproducibility.
    rng_mode : {"r", "numpy"}
        R-compatible integer seeds by default. Use numpy for historical outputs.
    replace : bool
        Sample cells with replacement.
    method : {"exact", "randomized"}
        ``"exact"`` (default) ports ``scTenifoldNet::pcNet`` 1.4.3 (per-gene
        PCR solved exactly from the Gram eigendecomposition); ``"randomized"``
        uses the faster randomized-SVD approximation of < 0.4.
    prior_network : DataFrame, dict or array-like, optional
        Prior gene regulatory network (two columns: regulators, targets).
        Prior edges keep their weight when the quantile filter would remove
        them; unknown genes are ignored.  No effect when ``q`` disables
        filtering.
    verbose : bool
        Print progress.

    Returns
    -------
    list of np.ndarray
        Each element is a (n_genes, n_genes) adjacency matrix.
    """
    if method not in ("exact", "randomized"):
        raise ValueError("'method' must be 'exact' or 'randomized'")
    gene_names = data_df.index.to_numpy()
    n_genes, n_cells = data_df.shape
    if n_cells < 1:
        raise ValueError("data_df must contain at least one cell (column)")
    rng = make_stream(random_state, rng_mode)
    use_all = n_samp_cells is None
    is_int_seed = (
        isinstance(random_state, (int, np.integer))
        and not isinstance(random_state, (bool, np.bool_))
    )

    cached_prior = prior_network
    if prior_network is not None:
        from .prior import parse_prior_edges

        cached_prior = parse_prior_edges(prior_network, list(gene_names))

    if verbose:
        label = "ALL" if use_all else str(n_samp_cells)
        _tlog(f"Building {n_nets} PC networks ({n_genes} genes, {label} cells)")
        if DEVICE.type == "cuda":
            p = torch.cuda.get_device_properties(DEVICE)
            print(f"  Device: {DEVICE}  |  {p.name}  |  {p.total_memory/1e9:.1f} GB")

    networks = []
    iterator = range(n_nets)
    if verbose and _HAS_TQDM:
        iterator = tqdm(iterator, desc="  Building PC networks", unit="net")

    for net_i in iterator:
        t0 = time.perf_counter()
        if use_all:
            sample = np.arange(n_cells)
        else:
            sample = rng.choice(n_cells, n_samp_cells, replace=replace)

        if _packed and DEVICE.type == "cuda":
            # Sizes vary with the number of constant rows per bootstrap.
            # Release inactive multi-GB slabs before a differently sized solve.
            if torch.cuda.memory_reserved(DEVICE) > 8 * 1024**3:
                torch.cuda.empty_cache()
        data_sub = data_df.iloc[:, sample].values
        if method == "exact":
            from .pcnet import pc_network_exact

            net = pc_network_exact(
                data_sub,
                n_comp=n_comp, q=q,
                scale_scores=scale_scores, symmetric=symmetric,
                gene_names=gene_names,
                prior_network=cached_prior, _packed=_packed,
            )
        else:
            net_seed = (int(random_state) + net_i if is_int_seed
                        else int(rng.integers(0, 2**31 - 1)))
            net = _make_one_pc_network(
                data_sub.astype(np.float32), gene_names,
                n_comp=n_comp, q=q,
                scale_scores=scale_scores, symmetric=symmetric,
                random_state=net_seed,
                prior_network=cached_prior,
            )
        networks.append(net)
        nnz = net.nnz if hasattr(net, "nnz") else np.count_nonzero(net)
        elapsed = time.perf_counter() - t0
        if verbose and _HAS_TQDM:
            iterator.set_postfix_str(f"{nnz} edges, {elapsed:.1f}s")
        elif verbose:
            _tlog(f"  Net {net_i+1}/{n_nets}: {nnz} edges, {elapsed:.1f}s")

    return networks


# ─── 3. Tensor Decomposition ─────────────────────────────────────────────────

def tensor_decompose_mean(
    networks: List[np.ndarray],
    gene_names: np.ndarray,
    verbose: bool = True,
) -> pd.DataFrame:
    """Average bootstrap networks into a single WT tensor.

    Legacy alternative that skips CP reconstruction and low-rank denoising.
    Accumulates in place and supports sparse CSR inputs without stacking a
    full 3-D array in host memory.
    """
    if not networks:
        raise ValueError("'networks' must contain at least one network")
    if verbose:
        _tlog(f"Averaging {len(networks)} networks -> WT tensor")

    n_rows, n_cols = networks[0].shape
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    for net in networks:
        if hasattr(net, "toarray"):
            for start in range(0, n_rows, 2048):
                stop = min(start + 2048, n_rows)
                out[start:stop] += net[start:stop].toarray()
        else:
            out += np.asarray(net, dtype=np.float64)
    out /= float(len(networks))
    vmax = float(np.max(np.abs(out))) if out.size else 0.0
    if vmax > 0.0:
        out /= vmax
    return pd.DataFrame(out, index=gene_names, columns=gene_names)


# ─── 4. Strict Direction ─────────────────────────────────────────────────────

def strict_direction(data: np.ndarray, lambd: float = 1.0) -> np.ndarray:
    """Zero the weaker direction of each (i,j)/(j,i) edge pair.

    Parameters
    ----------
    data : np.ndarray
        Square adjacency matrix.
    lambd : float
        0 = keep original; 1 = fully strict.
    """
    if lambd == 0:
        return data
    s = data.copy()
    s[np.abs(s) < np.abs(s.T)] = 0
    return (1 - lambd) * data + lambd * s


# ─── 5. Virtual Knockout ────────────────────────────────────────────────────

def virtual_knockout(
    wt_tensor: pd.DataFrame,
    ko_genes: List[str],
) -> pd.DataFrame:
    """Zero out the rows corresponding to ``ko_genes`` in the WT tensor.

    This implements the "default" KO method from scTenifoldKnk.
    """
    ko = wt_tensor.copy()
    ko.loc[ko_genes, :] = 0.0
    return ko


# ─── 6. Manifold Alignment ──────────────────────────────────────────────────

def _partial_alignment(X, Y, d, tol):
    """Apply the original directed Laplacian without forming a 2n-square array."""
    from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigs
    n = len(X)
    mu = .9 * ((X.sum() + n*n) + (Y.sum() + n*n)) / (2*n)
    x = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float64, device=DEVICE)
    y = torch.as_tensor(np.ascontiguousarray(Y), dtype=torch.float64, device=DEVICE)
    dx = x.sum(0) + (n + mu)
    dy = y.sum(0) + (n + mu)

    def apply(v):
        u, w = torch.as_tensor(v, dtype=torch.float64, device=DEVICE).chunk(2)
        first = dx*u - x.mv(u) - u.sum() - mu*w
        second = dy*w - y.mv(w) - w.sum() - mu*u
        return torch.cat((first, second)).cpu().numpy()

    op = LinearOperator((2*n, 2*n), matvec=apply, dtype=np.float64)
    # As in RSpectra, request twice the embedding dimension first; retry once
    # with a slightly larger Krylov target if ARPACK struggles on clustered modes.
    v0 = np.random.RandomState(0).standard_normal(2*n)
    candidates = [2 * d]
    retry_k = min(2 * n - 2, max(2 * d + 2, 3 * d))
    if retry_k > 2 * d:
        candidates.append(retry_k)

    last_err = None
    for k_req in candidates:
        try:
            vals, vecs = eigs(op, k=k_req, which="SR", tol=0., v0=v0)
        except (ArpackNoConvergence, ArpackError) as exc:
            last_err = exc
            continue
        valid = np.flatnonzero(vals.real > tol)
        if len(valid) < d:
            last_err = RuntimeError("Insufficient nonzero eigenmodes for alignment")
            continue
        chosen = valid[np.argsort(vals.real[valid], kind="stable")[:d]]
        failed_residual = False
        for i in chosen:
            v = vecs[:, i]
            residual = apply(v.real) + 1j * apply(v.imag) - vals[i]*v
            if not np.linalg.norm(residual) <= 1e-10 * max(1., abs(vals[i])):
                failed_residual = True
                break
        if failed_residual:
            last_err = RuntimeError("Directed eigenpair failed residual check")
            continue
        return vecs[:, chosen].real.copy()
    raise RuntimeError(str(last_err or "Directed partial eigensolve failed"))


def _dense_alignment(X, Y, d, tol, verbose):
    n = len(X)
    L = np.eye(n, dtype=np.float64)
    w_X, w_Y = X + 1, Y + 1
    w_XY = L * (0.9 * (np.sum(w_X) + np.sum(w_Y)) / (2 * n))

    W = -np.block([[w_X, w_XY], [w_XY.T, w_Y]])
    np.fill_diagonal(W, 0)
    np.fill_diagonal(W, -W.sum(axis=0))

    if verbose:
        _tlog(f"Eigendecomposition ({2*n}x{2*n}) on {DEVICE} ...")

    W_t = torch.from_numpy(W).to(DEVICE)
    if np.array_equal(W, W.T):
        evals, evecs = torch.linalg.eigh(W_t)
    else:
        # scTenifoldNet 1.4.3 selects the smallest real parts of the
        # eigenvalues and uses the real parts of the right eigenvectors.
        evals, evecs = torch.linalg.eig(W_t)
        evals, evecs = evals.real, evecs.real
    valid = torch.where(evals > tol)[0]
    if int(valid.numel()) < d:
        raise RuntimeError("Insufficient nonzero eigenmodes for alignment")
    selected = valid[torch.argsort(evals[valid], stable=True)[:d]]
    return evecs.index_select(1, selected).cpu().numpy()


def manifold_alignment(
    X_df: pd.DataFrame,
    Y_df: pd.DataFrame,
    d: int = MA_DIM,
    tol: float = 1e-8,
    verbose: bool = True,
) -> pd.DataFrame:
    """Laplacian eigenmaps with a general eigensolver for directed inputs.

    Parameters
    ----------
    X_df, Y_df : pd.DataFrame
        (n_genes, n_genes) adjacency matrices for WT and KO.
    d : int
        Embedding dimension.
    tol : float
        Eigenvalue tolerance.

    Returns
    -------
    pd.DataFrame
        (2 * n_shared, d) embedding.  Index labels are "X_{gene}", "Y_{gene}".
    """
    shared = [g for g in X_df.index if g in Y_df.index]
    if not shared:
        raise ValueError("No shared genes between WT and KO tensors")

    # Fix the basis ordering before solving. For complex conjugate pairs
    # the phase of the eigenvectors can depend on the input permutation.
    order = np.argsort([str(label) for label in shared], kind="stable")
    labels = [shared[i] for i in order]
    def ordered(frame):
        if list(frame.index) == labels and list(frame.columns) == labels:
            return frame.to_numpy(dtype=np.float64)
        return frame.loc[labels, labels].to_numpy(dtype=np.float64)

    X, Y = ordered(X_df), ordered(Y_df)
    n = len(shared)

    if n >= 4096 and 0 < d < n - 1:
        if verbose:
            _tlog(f"Partial eigendecomposition ({2*n}x{2*n}) on {DEVICE} with ARPACK")
        evecs = _partial_alignment(X, Y, d, tol)
    else:
        evecs = _dense_alignment(X, Y, d, tol, verbose)
    d_actual = evecs.shape[1]
    restore = np.argsort(order)
    evecs = evecs[np.r_[restore, n + restore]]

    x_lbl = [f"X_{g}" for g in shared]
    y_lbl = [f"Y_{g}" for g in shared]
    cols = [f"NLMA_{i+1}" for i in range(d_actual)]

    return pd.DataFrame(evecs, index=x_lbl + y_lbl, columns=cols)


# ─── 7. Differential Regulation ─────────────────────────────────────────────

def _boxcox_transform(d_metric: np.ndarray) -> np.ndarray:
    """Box-Cox power transform used by ``scTenifoldKnk::dRegulation()``.

    Faithful port of ``MASS::boxcox(dMetric ~ 1, plot = FALSE)``:

    * the response must be strictly positive; otherwise R raises an error and
      scTenifoldKnk keeps the raw distances (``nD <- dMetric``), which is what
      this function does too;
    * the response is divided by its geometric mean, as MASS does to remove
      the Jacobian from the profile likelihood;
    * the profile log-likelihood is maximised over
      ``seq(-2, 2, length.out = 1000)`` (zero excluded), with the Taylor
      series of ``log(y)`` used when ``|lambda| <= 1/50``;
    * the raw power transform of the R package is then applied:
      ``1 / d ** lambda`` when ``lambda < 0`` and ``d ** lambda`` otherwise.

    Degenerate input: constant distances give a zero residual sum of squares
    for every lambda, so R's profile log-likelihood is ``Inf`` everywhere and
    ``which.max`` picks the first grid value (lambda = -2).  That yields
    ``nD = d ** 2`` here as well (and a NaN Z-score downstream, as R's
    ``scale()``).
    """
    x = np.asarray(d_metric, dtype=float)
    if x.size < 2 or not np.all(np.isfinite(x)) or np.any(x <= 0):
        return x.copy()

    n = x.size
    y = x / np.exp(np.mean(np.log(x)))
    log_y = np.log(y)
    eps = 1.0 / 50.0
    lambdas = np.linspace(-2.0, 2.0, 1000)
    lambdas = lambdas[lambdas != 0.0]

    best_lambda = None
    best_ll = -np.inf
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for lam in lambdas:
            if abs(lam) > eps:
                yt = (np.power(y, lam) - 1.0) / lam
            else:
                yt = log_y * (
                    1.0 + (lam * log_y) / 2.0
                    * (1.0 + (lam * log_y) / 3.0
                       * (1.0 + (lam * log_y) / 4.0))
                )
            if not np.all(np.isfinite(yt)):
                continue
            rss = float(np.sum((yt - yt.mean()) ** 2))
            if not np.isfinite(rss):
                continue
            if rss <= 0:
                # Constant distances: R's log-likelihood is Inf for every
                # lambda and which.max() keeps the first grid value (-2).
                best_lambda = float(lam)
                break
            ll = -0.5 * n * np.log(rss)
            if ll > best_ll:
                best_ll = ll
                best_lambda = float(lam)
        if best_lambda is None:
            return x.copy()
        if best_lambda < 0:
            nD = 1.0 / np.power(x, best_lambda)
        else:
            nD = np.power(x, best_lambda)

    if not np.all(np.isfinite(nD)):
        return x.copy()
    return nD


def _empirical_null_pvalues(z: np.ndarray) -> np.ndarray:
    """Upper-tail p-values under an empirical null (Efron, 2004).

    The null ``N(delta, sigma)`` is estimated from the bulk of the Z-scores
    by robust central matching: ``delta = median(z)`` and
    ``sigma = 1.4826 * MAD(z)``.  This is an approximation of
    ``locfdr::locfdr()`` (used by the R package), not a bit-exact port.
    """
    z = np.asarray(z, dtype=float)
    finite = z[np.isfinite(z)]
    if finite.size < 3:
        return stats.norm.sf(z)
    delta = float(np.median(finite))
    mad = float(np.median(np.abs(finite - delta)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 0:
        return stats.norm.sf(z)
    return stats.norm.sf((z - delta) / sigma)


def _direction_columns(scores: np.ndarray, gene_names: Sequence[str],
                       is_ko: np.ndarray):
    """Predicted direction and signed score, as in scTenifoldKnk >= 2.0.

    The knocked-out genes are ``"down"`` by construction with a missing
    score; the others are ``"up"``/``"down"`` by the sign of their score.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.size != len(gene_names):
        raise ValueError("'direction' must have one score per gene")
    score = scores.copy()
    score[is_ko] = np.nan
    direction = np.where(is_ko | (score < 0), "down",
                         np.where(score > 0, "up", None)).astype(object)
    return direction, score


def _dr_statistics(
    d_metric: np.ndarray,
    gene_names: Sequence[str],
    is_ko: np.ndarray,
    noise_level: float = 0.0,
    empirical_null: bool = False,
    direction: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Box-Cox / Z-score / chi-square statistics of per-gene distances.

    Shared by the manifold-alignment (``differential_regulation``) and the
    heat-kernel (``differential_regulation_from_distances``) routes.
    """
    d_metric = np.asarray(d_metric, dtype=float)
    gene_names = list(gene_names)
    n = d_metric.size
    if len(gene_names) != n:
        raise ValueError(
            f"Got {len(gene_names)} gene names for {n} distances"
        )
    is_ko = np.asarray(is_ko, dtype=bool)
    if is_ko.size != n:
        raise ValueError("'is_ko' must have one entry per gene")
    if is_ko.all():
        raise ValueError(
            "At least one gene that was not knocked out is required to "
            "compute the expectation"
        )

    # Box-Cox transformation and Z-scores (sample sd, as R's scale()).
    # R's scale() returns NaN when the transformed distances are constant.
    nD = _boxcox_transform(d_metric)
    sd = float(np.std(nD, ddof=1)) if nD.size > 1 else 0.0
    Z = (nD - nD.mean()) / sd if sd > 0 else np.full(nD.shape, np.nan)

    # The knocked-out genes are perturbed by construction; their large
    # distances would inflate the expectation and hide the other genes
    E = float(np.mean(d_metric[~is_ko] ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        FC = d_metric ** 2 / E

    if empirical_null:
        method = (empirical_null if isinstance(empirical_null, str)
                  else "locfdr")
        if method == "robust":
            p_values = _empirical_null_pvalues(Z)
        else:
            try:
                from .empirical import empirical_null_pvalues

                p_values = empirical_null_pvalues(Z, method=method)
                if not np.all(np.isfinite(p_values)):
                    raise ValueError("empirical null fit is not finite")
            except Exception as exc:
                warnings.warn(
                    f"empirical null ({method}) failed ({exc}); using the "
                    "theoretical chi-square null instead",
                    UserWarning,
                )
                p_values = stats.chi2.sf(FC, df=1)
    else:
        p_values = stats.chi2.sf(FC, df=1)

    # Distances at the level of floating-point noise mean the gene did not
    # move between conditions; ranking them against each other would flag noise
    p_values = np.asarray(p_values, dtype=float).copy()
    is_noise = d_metric <= noise_level
    p_values[is_noise] = 1.0
    if is_noise.all():
        warnings.warn(
            "No gene differs between the two conditions beyond numerical "
            "noise; all p-values were set to 1"
        )
    p_adjusted = cal_fdr(p_values)

    out = pd.DataFrame({
        "Gene": gene_names,
        "Distance": d_metric,
        "boxcox_transformed_distance": nD,
        "Z": Z,
        "FC": FC,
        "p-value": p_values,
        "adjusted_p-value": p_adjusted,
    })

    if direction is not None:
        if isinstance(direction, pd.Series):
            direction = direction.reindex(gene_names).to_numpy(dtype=float)
        direction = np.asarray(direction, dtype=float)
        if direction.size != n:
            raise ValueError(
                f"'direction' must have {n} scores, got {direction.size}"
            )
        dir_col, score_col = _direction_columns(direction, gene_names, is_ko)
        out["direction"] = dir_col
        out["directionScore"] = score_col

    out = out.sort_values("p-value", ascending=True).reset_index(drop=True)
    n_sig = int((out["adjusted_p-value"] < 0.05).sum())
    print(f"  Differential regulation: {n_sig}/{n} significant genes (FDR < 0.05)")
    return out


def _resolve_ko_genes(
    ko_genes,
    gene_names: Sequence[str],
) -> np.ndarray:
    """Boolean mask of knocked-out genes for the FC expectation.

    ``ko_genes`` (a string or a sequence) is validated against the genes and
    de-duplicated, as ``scTenifoldKnk`` does with ``gKO <- unique(gKO)``.
    ``None`` means the knocked-out genes are unknown, so no gene is excluded
    (R's ``dRegulation(ma)`` with ``gKO = NULL``).
    """
    gene_names = list(gene_names)
    n = len(gene_names)
    if ko_genes is None:
        return np.zeros(n, dtype=bool)
    if isinstance(ko_genes, str):
        ko_genes = [ko_genes]
    ko_genes = list(dict.fromkeys(ko_genes))
    gene_set = set(gene_names)
    missing = [g for g in ko_genes if g not in gene_set]
    if missing:
        raise ValueError(
            "The following genes are not present in the data: "
            + ", ".join(str(g) for g in missing)
        )
    ko_set = set(ko_genes)
    return np.array([g in ko_set for g in gene_names])


def differential_regulation(
    ma_df: pd.DataFrame,
    n_ko_genes: Optional[int] = None,
    ko_genes: Optional[Union[str, List[str]]] = None,
    noise_level: Optional[float] = None,
    empirical_null: bool = False,
    direction: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Compute differential regulation scores from manifold alignment.

    Parameters
    ----------
    ma_df : pd.DataFrame
        Output of :func:`manifold_alignment`.
    n_ko_genes : int, optional
        Deprecated rank-based fallback.  Only used when ``ko_genes`` is None
        *and* explicitly requested; the default (None) excludes no gene, as
        R's ``dRegulation(ma)`` with ``gKO = NULL``.
    ko_genes : str or list of str or None
        Names of knocked-out genes.  These genes are excluded from the FC
        baseline by identity (not rank) and validated like R: a string is
        accepted as one gene, duplicates are removed, and unknown genes raise
        ``ValueError``.
    noise_level : float or None
        Distances at or below this value are treated as floating-point noise
        and get a p-value of 1.  Default: ``sqrt(eps) * max(|coordinates|)``,
        as in scTenifoldKnk >= 1.1.4.
    empirical_null : bool
        Use the robust empirical null instead of the theoretical chi-square
        null (approximation of ``locfdr``).
    direction : sequence of float or None
        Signed direction scores (one per gene).  When given, ``direction``
        and ``directionScore`` columns are appended.

    Returns
    -------
    pd.DataFrame
        Columns: Gene, Distance, boxcox_transformed_distance, Z, FC,
        p-value, adjusted_p-value (and direction, directionScore).
    """
    all_names = ma_df.index.to_list()
    gene_names = [g[2:] for g in all_names if g.startswith("X_")]
    n = len(gene_names)

    if n * 2 != len(all_names):
        raise ValueError("Gene count mismatch in manifold alignment result")
    if any(not str(g).startswith("X_") for g in all_names[:n]) or any(
            not str(g).startswith("Y_") for g in all_names[n:]):
        raise ValueError(
            "Genes are not ordered as expected: X_ genes must be followed by "
            "Y_ genes in the same order"
        )
    if [str(g)[2:] for g in all_names[:n]] != [str(g)[2:] for g in all_names[n:]]:
        raise ValueError(
            "Genes are not ordered as expected: X_ genes must be followed by "
            "Y_ genes in the same order"
        )

    values = ma_df.values
    d_metrics = np.array([
        np.linalg.norm(values[i, :] - values[i + n, :])
        for i in range(n)
    ])

    if noise_level is None:
        noise_level = (float(np.sqrt(np.finfo(float).eps) * np.max(np.abs(values)))
                       if values.size else 0.0)

    if ko_genes is None and n_ko_genes:
        # Explicit legacy mode: exclude the genes with the largest distances.
        order = np.argsort(d_metrics)[::-1]
        is_ko = np.zeros(n, dtype=bool)
        is_ko[order[:int(n_ko_genes)]] = True
    else:
        is_ko = _resolve_ko_genes(ko_genes, gene_names)

    return _dr_statistics(
        d_metrics, gene_names, is_ko,
        noise_level=noise_level,
        empirical_null=empirical_null,
        direction=direction,
    )


def differential_regulation_from_distances(
    d_metric: Union[np.ndarray, pd.Series],
    gene_names: Optional[Sequence[str]] = None,
    ko_genes: Optional[Union[str, List[str]]] = None,
    noise_level: float = 0.0,
    empirical_null: bool = False,
    direction: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Differential regulation statistics from a distance vector.

    Used by the heat-kernel manifold alignment route
    (``scTenifoldKnk(ma_method = "heat")``), where the perturbation distance
    of every gene is read directly from the heat kernel.

    Parameters
    ----------
    d_metric : array-like
        One non-negative perturbation distance per gene.
    gene_names : sequence of str, optional
        Gene names, in the same order as ``d_metric``.  A
        :class:`pandas.Series` supplies them through its index when omitted.
    ko_genes : str or list of str, optional
        Knocked-out genes, excluded from the FC expectation and validated
        like :func:`differential_regulation`.
    noise_level : float
        Distances at or below this value get a p-value of 1.  Default: 0.
    empirical_null : bool
        Use the robust empirical null instead of the chi-square null.
    direction : sequence of float or None
        Signed direction scores (one per gene).

    Returns
    -------
    pd.DataFrame
        Same columns as :func:`differential_regulation`.
    """
    if isinstance(d_metric, pd.Series):
        if gene_names is None:
            gene_names = list(d_metric.index)
        d_metric = d_metric.to_numpy()
    d_metric = np.asarray(d_metric, dtype=float)
    if gene_names is None:
        gene_names = [str(i) for i in range(d_metric.size)]
    if len(gene_names) != d_metric.size:
        raise ValueError("'gene_names' must have one entry per distance")

    is_ko = _resolve_ko_genes(ko_genes, gene_names)

    return _dr_statistics(
        d_metric, gene_names, is_ko,
        noise_level=noise_level,
        empirical_null=empirical_null,
        direction=direction,
    )


# ─── High-level API ──────────────────────────────────────────────────────────

def _ma_distance_vector(ma_df: pd.DataFrame) -> pd.Series:
    """Euclidean distance between the WT and KO embeddings of each gene."""
    all_names = ma_df.index.to_list()
    gene_names = [g[2:] for g in all_names if g.startswith("X_")]
    n = len(gene_names)
    if n * 2 != len(all_names):
        raise ValueError("Gene count mismatch in manifold alignment result")
    values = ma_df.values
    d = np.array([
        np.linalg.norm(values[i, :] - values[i + n, :]) for i in range(n)
    ])
    return pd.Series(d, index=gene_names)


class scTenifoldKnkCUDA:
    """Single-sample virtual-knockout workflow (CUDA-accelerated).

    Implements the scTenifoldKnk 2.0 workflow.  In single-knockout mode
    :meth:`run` returns a differential regulation table; in
    transcriptome-wide mode (:meth:`run_transcriptome_wide`) every gene (or a
    subset) is perturbed in turn and a perturbation-distance matrix is
    returned, read from one heat kernel by default.

    Parameters
    ----------
    data : pd.DataFrame
        genes x cells expression matrix (raw counts are expected; see ``cpm``).
    ko_genes : str or list of str or None
        Gene name(s) to knock out together in one experiment.  Required for
        :meth:`run`; optional in transcriptome-wide mode (None = every gene).
    n_nets : int
        Number of bootstrap PC networks.
    n_samp_cells : int or None
        Cells per subsample (None = all cells).
    n_comp : int
        PC components per gene regression.
    q : float
        Quantile threshold for edge pruning.
    strict_lambda : float
        Direction pruning strength (0 = off).
    ma_dim : int
        Manifold alignment dimension.
    ma_method : {"manifold", "heat", None}
        How WT and KO networks are compared.  None (default) selects
        ``"heat"`` in transcriptome-wide mode and ``"manifold"`` otherwise,
        as in scTenifoldKnk 2.0.
    ma_heat_t : float
        Diffusion time of the heat kernel (``ma_method="heat"``).
    direction : bool
        Predict the direction (up/down) of each gene's response
        (scTenifoldKnk >= 2.0).  Default: True.
    direction_t : float
        Diffusion time of the correlation heat kernel used for the direction.
    regress_lib_size : bool
        Regress log library size out of log1p(CPM) expression before the
        correlation kernel used for the direction.
    empirical_null : bool
        Use the robust empirical null for p-values instead of the chi-square
        null (approximation of scTenifoldKnk's ``dr_empiricalNull``).
    cpm : bool
        Apply CPM normalization after QC, as in the R pipeline.  Set False
        when the input is already normalized (the pre-0.4 behaviour).
    pc_method : {"exact", "randomized"}
        ``"exact"`` (default) ports ``scTenifoldNet::pcNet`` 1.4.3, matching
        the R network construction; ``"randomized"`` keeps the faster
        randomized-SVD approximation of 0.4.
    td_method : {"cp", "mean"}
        ``"cp"`` (default) is the rank-``td_k`` CP decomposition used by
        scTenifoldKnk; ``"mean"`` is the bootstrap mean (0.4 behaviour).
    td_k : int
        Rank of the CP decomposition (scTenifoldKnk default: 3).
    td_max_iter, td_max_error : int, float
        CP-ALS iteration cap and stopping tolerance (R defaults: 1000, 1e-5).
    td_n_decimal : int
        Decimals kept after the CP reconstruction (R default: 3).
    prior_network : DataFrame, dict or array-like, optional
        Prior gene regulatory network (two columns: regulators, targets), as
        in scTenifoldKnk's ``nc_priorNetwork``.  Prior edges keep their
        regression weight when the quantile filter would remove them.
    check_mem : bool
        Estimate peak memory after QC and warn when it exceeds the memory
        currently available (port of ``scTenifoldNet::checkMemory``).
    transcriptome_wide : bool
        Perturb every gene (or ``ko_genes``) separately instead of one
        experiment.  Used by :meth:`run` to dispatch.
    random_state : int
        Integer seed for reproducibility.
    rng_mode : {"r", "numpy"}
        R-compatible integer seeds by default. Use numpy for historical outputs.
    r_numerics : bool
        Use Rscript for the final spectral alignment. Manifold also needs RSpectra.
    qc_kws : dict, optional
        Keyword arguments forwarded to :func:`run_qc`.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        ko_genes: Optional[Union[str, List[str]]] = None,
        n_nets: int = 10,
        n_samp_cells: Optional[int] = 500,
        n_comp: int = N_COMP,
        q: float = Q_THRESH,
        strict_lambda: float = STRICT_LAMBDA,
        ma_dim: int = MA_DIM,
        ma_method: Optional[str] = None,
        ma_heat_t: float = 10.0,
        direction: bool = True,
        direction_t: float = 5.0,
        regress_lib_size: bool = False,
        empirical_null: bool = False,
        cpm: bool = True,
        pc_method: str = "exact",
        td_method: str = "cp",
        td_k: int = 3,
        td_max_iter: int = 1000,
        td_max_error: float = 1e-5,
        td_n_decimal: int = 3,
        prior_network=None,
        check_mem: bool = True,
        transcriptome_wide: bool = False,
        random_state: int = DEFAULT_RANDOM_SEED,
        qc_kws: Optional[dict] = None,
        rng_mode: str = "r",
        r_numerics: bool = False,
    ):
        if isinstance(data, pd.DataFrame) and data.index.has_duplicates:
            raise ValueError(
                "Input expression matrix 'data' must not contain duplicate "
                "gene names in its index"
            )
        self.data = data
        if ko_genes is None:
            self.ko_genes: List[str] = []
        elif isinstance(ko_genes, str):
            self.ko_genes = [ko_genes]
        else:
            self.ko_genes = list(ko_genes)
        # R: gKO <- unique(gKO) -- duplicate genes must not double the effect
        self.ko_genes = list(dict.fromkeys(self.ko_genes))
        self.n_nets = n_nets
        self.n_samp_cells = n_samp_cells
        self.n_comp = n_comp
        self.q = q
        self.strict_lambda = strict_lambda
        self.ma_dim = ma_dim
        if ma_method not in (None, "manifold", "heat"):
            raise ValueError("'ma_method' must be 'manifold', 'heat' or None")
        self.ma_method = ma_method
        self.ma_heat_t = ma_heat_t
        self.direction = direction
        self.direction_t = direction_t
        self.regress_lib_size = regress_lib_size
        self.empirical_null = empirical_null
        self.cpm = cpm
        if pc_method not in ("exact", "randomized"):
            raise ValueError("'pc_method' must be 'exact' or 'randomized'")
        self.pc_method = pc_method
        if td_method not in ("cp", "mean"):
            raise ValueError("'td_method' must be 'cp' or 'mean'")
        self.td_method = td_method
        self.td_k = int(td_k)
        self.td_max_iter = int(td_max_iter)
        self.td_max_error = float(td_max_error)
        self.td_n_decimal = int(td_n_decimal)
        self.prior_network = prior_network
        self.check_mem = bool(check_mem)
        self.transcriptome_wide = transcriptome_wide
        if rng_mode not in ("r", "numpy"):
            raise ValueError("rng_mode must be 'r' or 'numpy'")
        if r_numerics and (
            rng_mode != "r"
            or isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer))
            or not (-2147483647 <= int(random_state) <= 2147483647)
        ):
            raise ValueError(
                "r_numerics requires rng_mode='r' and a 32-bit integer seed "
                "in [-2147483647, 2147483647]"
            )
        self.r_numerics = r_numerics
        self.rng_mode = rng_mode
        self.random_state = random_state
        self.qc_kws = qc_kws or {}

        # Intermediate results
        self.qc_counts: Optional[pd.DataFrame] = None
        self.cpm_data: Optional[pd.DataFrame] = None
        self.networks: Optional[List[np.ndarray]] = None
        self.wt_tensor: Optional[pd.DataFrame] = None
        self.ko_tensor: Optional[pd.DataFrame] = None
        self.ma_result: Optional[pd.DataFrame] = None
        self.d_reg: Optional[pd.DataFrame] = None
        self.tw_result: Optional[TranscriptomeWideResult] = None

    # -- pipeline stages ----------------------------------------------------
    def _resolve_ma_method(self) -> str:
        if self.ma_method is not None:
            return self.ma_method
        return "heat" if self.transcriptome_wide else "manifold"

    def prepare(self) -> "scTenifoldKnkCUDA":
        """Run QC, CPM normalization, network construction and WT tensor.

        Results are cached; calling :meth:`run` afterwards does not rebuild
        the network.  Returns ``self``.
        """
        if self.wt_tensor is not None:
            return self

        total = time.perf_counter()

        # 1. QC
        _tlog("Step 1/6: Quality Control")
        t0 = time.perf_counter()
        self.qc_counts = run_qc(self.data, **self.qc_kws)
        _tlog(f"  -> {self.qc_counts.shape[0]} genes x "
              f"{self.qc_counts.shape[1]} cells ({time.perf_counter()-t0:.1f}s)")

        if self.qc_counts.shape[1] == 0:
            raise ValueError(
                "No cells remained after quality control; relax min_lib_size, "
                "max_mt_ratio or remove_outlier_cells"
            )
        if self.qc_counts.shape[0] <= self.n_comp:
            raise ValueError(
                f"Too few genes remained after quality control "
                f"({self.qc_counts.shape[0]}) for n_comp={self.n_comp}"
            )

        if self.ko_genes:
            missing = [g for g in self.ko_genes if g not in self.qc_counts.index]
            if missing:
                raise ValueError(f"KO genes not found after QC: {missing}")

        # R: scTenifoldNet::checkMemory() after QC, before building networks
        if self.check_mem:
            try:
                from .memory import check_memory

                check_memory(self.qc_counts.shape[0], self.n_nets)
            except Exception as exc:  # never let the estimate stop the run
                warnings.warn(f"memory check skipped: {exc}", UserWarning)

        # 2. CPM normalization (scTenifoldNet::cpmNormalization)
        if self.cpm:
            _tlog("Step 2/6: CPM normalization")
            self.cpm_data = cpm_normalize(self.qc_counts)
        else:
            self.cpm_data = self.qc_counts.copy()

        # 3. PC networks
        _tlog(f"Step 3/6: PC Network Construction ({self.pc_method})")
        t0 = time.perf_counter()
        packed = (DEVICE.type == "cuda" and self.td_method == "cp" and
                  self.pc_method == "exact" and self.cpm_data.shape[0] >= 8192 and self.q >= .8)
        self.networks = build_pc_networks(
            self.cpm_data,
            n_nets=self.n_nets,
            n_samp_cells=self.n_samp_cells,
            n_comp=self.n_comp,
            q=self.q,
            random_state=self.random_state,
            method=self.pc_method,
            rng_mode=self.rng_mode,
            _packed=packed,
            prior_network=self.prior_network,
        )
        _tlog(f"  -> {len(self.networks)} networks "
              f"({time.perf_counter()-t0:.1f}s)")

        # 4. Tensor decomposition (CP by default, as scTenifoldKnk)
        _tlog(f"Step 4/6: Tensor Decomposition ({self.td_method})")
        t0 = time.perf_counter()
        if self.td_method == "cp":
            from .tensor import tensor_decompose_cp
            if packed:
                torch.cuda.empty_cache()

            wt = tensor_decompose_cp(
                self.networks,
                gene_names=self.qc_counts.index.to_numpy(),
                k=self.td_k,
                max_iter=self.td_max_iter,
                tol=self.td_max_error,
                n_decimal=self.td_n_decimal,
                random_state=self.random_state,
                rng_mode=self.rng_mode,
            )
        else:
            wt = tensor_decompose_mean(self.networks,
                                       self.qc_counts.index.to_numpy())
        del self.networks
        self.networks = None
        # Enforce directionality, drop the diagonal and transpose so that rows
        # are regulators (outgoing edges), as in scTenifoldKnk
        wt_arr = strict_direction(wt.values, self.strict_lambda).T.copy()
        np.fill_diagonal(wt_arr, 0)
        self.wt_tensor = pd.DataFrame(
            wt_arr, index=wt.index, columns=wt.columns
        )
        _tlog(f"  -> WT tensor {self.wt_tensor.shape} "
              f"({time.perf_counter()-t0:.1f}s)")
        _tlog(f"Network prepared in {time.perf_counter()-total:.1f}s")
        return self

    def _alignment(self, ko, verbose=True):
        if self.r_numerics:
            from ._r_numerics import alignment
            return alignment(self.wt_tensor, ko, self.ma_dim, self.random_state)
        return manifold_alignment(self.wt_tensor, ko, d=self.ma_dim, verbose=verbose)

    def _reference_heat(self):
        if self.r_numerics:
            from ._r_numerics import heat_matrix
            return heat_matrix(self.wt_tensor, self.ma_heat_t)
        return None

    def _direction_scores(self, ko_sets: List[List[str]]) -> Optional[pd.DataFrame]:
        if not self.direction:
            return None
        from .heat import knockout_direction

        _tlog(f"Direction kernel (t={self.direction_t}) for {len(ko_sets)} knockout(s)")
        return knockout_direction(
            self.qc_counts,
            gKO=ko_sets,
            genes=list(self.wt_tensor.index),
            t=self.direction_t,
            regress_lib_size=self.regress_lib_size,
        )

    # -- single / multi-gene knockout --------------------------------------
    def run(self) -> Union[pd.DataFrame, TranscriptomeWideResult]:
        """Execute the pipeline.

        Returns a differential regulation table in single/multi-gene mode and
        a :class:`TranscriptomeWideResult` in transcriptome-wide mode.
        """
        if self.transcriptome_wide:
            return self.run_transcriptome_wide()
        if not self.ko_genes:
            raise ValueError(
                "At least one gene symbol must be provided in 'ko_genes' "
                "to perform the knockout"
            )

        total = time.perf_counter()
        self.prepare()
        method = self._resolve_ma_method()
        ko_sets = [list(self.ko_genes)]

        # A gene without outgoing edges leaves the network unchanged, so any
        # hits are numerical noise (R scTenifoldKnk >= 1.1.1 warns here too).
        outgoing = (self.wt_tensor.loc[self.ko_genes].to_numpy() != 0).sum(axis=1)
        no_edges = [g for g, n_edges in zip(self.ko_genes, outgoing)
                    if n_edges == 0]
        if no_edges:
            if len(no_edges) == len(self.ko_genes):
                warnings.warn(
                    f"{', '.join(self.ko_genes)} "
                    f"{'has' if len(self.ko_genes) == 1 else 'have'} no "
                    "outgoing edges in the WT network; the knockout does not "
                    "change the network and the differential regulation "
                    "results reflect only numerical noise. Consider "
                    "empirical_null=True.",
                    UserWarning,
                )
            else:
                warnings.warn(
                    "The following genes have no outgoing edges in the WT "
                    "network, so knocking them out has no effect: "
                    + ", ".join(no_edges),
                    UserWarning,
                )

        # 5. Virtual knockout: zero the outgoing edges of the KO gene(s)
        _tlog(f"Step 5/6: Virtual knockout of {self.ko_genes}")
        self.ko_tensor = virtual_knockout(self.wt_tensor, self.ko_genes)

        direction = None
        if self.direction:
            direction = self._direction_scores(ko_sets).iloc[0].reindex(
                self.wt_tensor.index
            )

        # 6. Manifold alignment
        if method == "heat":
            from .heat import hk_manifold_alignment

            _tlog(f"Step 6/6: Heat manifold alignment (t={self.ma_heat_t})")
            distances = hk_manifold_alignment(
                self.wt_tensor, self.qc_counts, gKO=ko_sets,
                t=self.ma_heat_t, H=self._reference_heat(),
            ).iloc[0]
            noise_level = float(
                np.sqrt(np.finfo(float).eps) * np.max(np.abs(distances.to_numpy()))
            )
            self.d_reg = differential_regulation_from_distances(
                distances,
                gene_names=list(self.wt_tensor.index),
                ko_genes=self.ko_genes,
                noise_level=noise_level,
                empirical_null=self.empirical_null,
                direction=direction,
            )
        else:
            _tlog("Step 6/6: Manifold Alignment")
            self.ma_result = self._alignment(self.ko_tensor)
            self.d_reg = differential_regulation(
                self.ma_result,
                ko_genes=self.ko_genes,
                empirical_null=self.empirical_null,
                direction=direction,
            )

        _tlog(f"Total: {time.perf_counter()-total:.1f}s")
        return self.d_reg

    # -- transcriptome-wide perturbation -----------------------------------
    def run_transcriptome_wide(
        self,
        target_genes: Optional[Sequence[str]] = None,
    ) -> TranscriptomeWideResult:
        """Perturb each target gene in turn and return all distances at once.

        With ``ma_method="heat"`` (default in this mode) the heat kernel of the
        WT network is computed once and every knockout is read from it, so the
        cost does not grow with the number of knockouts.  With
        ``ma_method="manifold"`` a full manifold alignment is run per gene.
        """
        total = time.perf_counter()
        self.prepare()
        method = self._resolve_ma_method()
        genes = list(self.wt_tensor.index)
        from .heat import hk_manifold_alignment
        from .perturbation import TranscriptomeWideResult

        if target_genes is None:
            target = list(self.ko_genes) if self.ko_genes else genes
        else:
            target = [g for g in target_genes]
            if isinstance(target_genes, str):
                target = [target_genes]
        missing = [g for g in target if g not in genes]
        if missing:
            raise ValueError(
                f"The following genes are not present in the WT network: {missing}"
            )

        _tlog(f"Step 5/5: Perturbing {len(target)} gene(s) "
              f"transcriptome-wide ({method} alignment)")

        if method == "heat":
            t0 = time.perf_counter()
            distances = hk_manifold_alignment(
                self.wt_tensor, self.qc_counts,
                gKO=[[g] for g in target], t=self.ma_heat_t, H=self._reference_heat(),
            )
            max_dist = np.max(np.abs(distances.to_numpy(dtype=float)), axis=1) if distances.size else np.zeros(len(target))
            noise_levels = pd.Series(
                np.sqrt(np.finfo(float).eps) * max_dist,
                index=target,
            )
            _tlog(f"  -> {distances.shape} perturbation distances "
                  f"({time.perf_counter()-t0:.1f}s)")
        else:
            rows = {}
            ma_noises = {}
            iterator = target
            if _HAS_TQDM:
                iterator = tqdm(target, desc="  Perturbing genes", unit="gene")
            t0 = time.perf_counter()
            for g in iterator:
                ko = self.wt_tensor.copy()
                ko.loc[g, :] = 0.0
                ma = self._alignment(ko, verbose=False)
                ma_vals = ma.to_numpy(dtype=float)
                ma_noises[g] = (
                    float(np.sqrt(np.finfo(float).eps) * np.max(np.abs(ma_vals)))
                    if ma_vals.size else 0.0
                )
                rows[g] = _ma_distance_vector(ma)
            distances = pd.DataFrame(rows).T.reindex(columns=genes)
            noise_levels = pd.Series(ma_noises).reindex(target)
            _tlog(f"  -> {distances.shape} perturbation distances "
                  f"({time.perf_counter()-t0:.1f}s)")

        directions = None
        direction_scores = None
        if self.direction:
            t0 = time.perf_counter()
            direction_scores = self._direction_scores([[g] for g in target])
            directions = pd.DataFrame(
                np.sign(direction_scores.to_numpy(dtype=float)),
                index=target, columns=list(direction_scores.columns),
            )
            _tlog(f"  -> {directions.shape} perturbation directions "
                  f"({time.perf_counter()-t0:.1f}s)")

        self.tw_result = TranscriptomeWideResult(
            wt_network=self.wt_tensor,
            distances=distances,
            directions=directions,
            ko_genes=target,
            metadata={
                "ma_method": method,
                "ma_heat_t": self.ma_heat_t,
                "direction_t": self.direction_t,
                "regress_lib_size": self.regress_lib_size,
                "n_nets": self.n_nets,
                "n_samp_cells": self.n_samp_cells,
                "n_comp": self.n_comp,
                "q": self.q,
                "cpm": self.cpm,
                "random_state": self.random_state,
                "rng_mode": self.rng_mode,
                "r_numerics": self.r_numerics,
                # signed direction scores (perturbationDirections holds their sign)
                "direction_scores": direction_scores,
                # per-knockout floating-point noise thresholds matching single-KO runs
                "noise_levels": noise_levels,
            },
        )
        _tlog(f"Total: {time.perf_counter()-total:.1f}s")
        return self.tw_result
