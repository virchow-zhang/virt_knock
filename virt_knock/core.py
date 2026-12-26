"""
Core algorithm: scTenifoldKnk pipeline with CUDA acceleration.

Reference
---------
Osorio, D., Zhong, Y., Li, G., Xu, Q., Yang, Y., Tian, Y., Chapkin, R. S.,
Huang, J. Z., & Cai, J. J. (2022). scTenifoldKnk: An efficient virtual
knockout tool for gene function predictions via single-cell gene regulatory
network perturbation. Patterns, 3(3), 100434.
"""

import time
import warnings
from typing import Iterable, Iterator, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy import linalg, sparse, stats

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


# ─── Global defaults ─────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

# PC network parameters
N_COMP = 3              # Principal components per gene regression
Q_THRESH = 0.95          # Quantile threshold for edge pruning
R_OVERSAMPLE = 10        # Oversampling for randomized SVD
BATCH_SIZE = 64          # Genes per GPU batch

# Pipeline parameters
STRICT_LAMBDA = 0.0
MA_DIM = 2

DEFAULT_RANDOM_SEED = 42

# ─── Utilities ───────────────────────────────────────────────────────────────

def _tlog(msg: str):
    print(f"  [{time.strftime('%H:%M:%S')}] {msg}")


def cal_fdr(p_vals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment."""
    p_vals = np.asarray(p_vals, dtype=float)
    order = np.argsort(p_vals)
    ranked = p_vals[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted[adjusted > 1] = 1
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


# ─── 1. Quality Control ─────────────────────────────────────────────────────

def run_qc(
    df: pd.DataFrame,
    min_lib_size: float = 1000,
    remove_outlier_cells: bool = True,
    min_percent: float = 0.05,
    min_exp_avg: float = 0.05,
    min_exp_sum: float = 25,
) -> pd.DataFrame:
    """Filter genes and cells by standard single-cell QC metrics.

    Parameters
    ----------
    df : pd.DataFrame
        genes × cells expression matrix.
    min_lib_size : float
        Minimum library size per cell.
    remove_outlier_cells : bool
        Remove cells whose library size falls outside 1.5 × IQR.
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
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Expression data must be finite")
    X = df.copy()
    X[X < 0] = 0

    lib_size = X.sum(axis=0)
    before = X.shape[1]
    X = X.loc[:, lib_size >= min_lib_size]
    print(f"  Cells removed (lib size < {min_lib_size}): {before - X.shape[1]}")

    if remove_outlier_cells:
        lib_size = X.sum(axis=0)
        q1, q3 = lib_size.quantile([0.25, 0.75])
        iqr = q3 - q1
        before = X.shape[1]
        mask = (lib_size >= q1 - 1.5 * iqr) & (lib_size <= q3 + 1.5 * iqr)
        X = X.loc[:, mask]
        print(f"  Outlier cells removed: {before - X.shape[1]}")

    before = X.shape[0]
    X = X[(X != 0).mean(axis=1) >= min_percent]
    print(f"  Genes removed (< {min_percent*100:.0f}% cells): {before - X.shape[0]}")

    before = X.shape[0]
    if X.shape[1] > 500:
        X = X.loc[X.mean(axis=1) >= min_exp_avg, :]
    else:
        X = X.loc[X.sum(axis=1) >= min_exp_sum, :]
    print(f"  Low-expression genes removed: {before - X.shape[0]}")

    return X


# ─── 2. PC Network Construction (CUDA) ──────────────────────────────────────

def _standardize(X_t: torch.Tensor) -> torch.Tensor:
    """(cells, genes) -> zero mean, unit variance."""
    means = X_t.mean(dim=0, keepdim=True)
    stds = X_t.std(dim=0, keepdim=True)
    stds[stds == 0] = 1.0
    return (X_t - means) / stds


def _gram_regression(projected, indices, n_comp, n_cells):
    """Batched truncated PCR on the small, symmetric left Gram matrices.

    Each batch member has its own excluded response column. Save Q.T @ y,
    then clear that column in a private double-precision copy of Q.T @ X.
    For retained left modes U, coefficients are B.T U diag(1/s²) U.T Q.T y.
    """
    rows = torch.arange(len(indices), device=projected.device)
    rhs = projected[rows, :, indices].double().unsqueeze(-1)
    predictors = projected.to(dtype=torch.float64, copy=True)
    predictors[rows, :, indices] = 0
    gram = predictors @ predictors.transpose(1, 2)
    values, modes = torch.linalg.eigh(gram)
    values = values[:, -n_comp:]
    modes = modes[:, :, -n_comp:]
    rtol = torch.finfo(projected.dtype).eps * max(n_cells, projected.shape[-1]-1)
    keep = values > rtol**2 * values[:, -1:]
    inverse = torch.where(keep, values.reciprocal(), 0)
    scores = (modes.transpose(1, 2) @ rhs) * inverse.unsqueeze(-1)
    weights = predictors.transpose(1, 2) @ (modes @ scores)
    return weights.squeeze(-1).to(projected.dtype)


def _make_one_pc_network(
    data_np: np.ndarray,
    n_comp: int = N_COMP,
    q: float = Q_THRESH,
    scale_scores: bool = True,
    symmetric: bool = False,
    random_state: int = DEFAULT_RANDOM_SEED,
    pc_solver: str = "svd",
) -> np.ndarray:
    """Build a single PC network on GPU via batched randomized-SVD regression.

    For each gene k, regress y = X[:,k] on Xi = X[:, ~k] using a low-rank
    (n_comp) approximation obtained from randomized SVD.

    Optimisation: precompute XΩ once, then for each gene k the random
    projection of Xi is obtained via the rank-1 update
        Xi_omega_k = XΩ - outer(x_k, ω_row_k).
    """
    n_genes, n_cells = data_np.shape
    if pc_solver not in ("svd", "gram"):
        raise ValueError("pc_solver must be 'svd' or 'gram'")
    max_rank = min(n_cells - 1, n_genes - 1)
    if not 1 <= n_comp <= max_rank:
        raise ValueError(f"n_comp must be between 1 and {max_rank} for this sample")
    r = min(n_comp + R_OVERSAMPLE, n_cells, n_genes - 1)

    X = torch.from_numpy(data_np.T.astype(np.float32, copy=False)).to(DEVICE)
    X_std = _standardize(X)

    generator = torch.Generator(device=DEVICE).manual_seed(int(random_state))
    omega = torch.randn(n_genes, r, device=DEVICE, dtype=DTYPE, generator=generator)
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
        M = M_f.reshape(bs, Q.shape[-1], n_genes)              # (bs, r, n_genes)

        if pc_solver == "gram":
            A[batch_idx] = _gram_regression(M, batch_idx, n_comp, n_cells)
            del Y, Q, M, M_f, QT_f, X_cols, omega_rows
            continue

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
            # Bootstrap duplicates and constant predictors can reduce the rank.
            cutoff = torch.finfo(S_B.dtype).eps * max(n_cells, n_genes - 1) * S_B[0]
            nrm[S_B <= cutoff] = torch.inf
            score = score / nrm.unsqueeze(0)

            y = X_std[:, k]
            betas = coef @ (score.T @ y)
            A[k, mask] = betas

        del Y, Q, M, M_f, QT_f, X_cols, omega_rows

    A_np = A.cpu().numpy()
    del A, X, X_std, X_omega, omega

    if symmetric:
        A_np = (A_np + A_np.T) / 2

    abs_A = np.abs(A_np)
    if scale_scores:
        vmax = np.max(abs_A)
        if vmax > 0:
            A_np = A_np / vmax

    A_np[abs_A < np.quantile(abs_A, q)] = 0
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
    random_state: int = DEFAULT_RANDOM_SEED,
    replace: bool = True,
    verbose: bool = True,
    pc_solver: str = "svd",
) -> List[np.ndarray]:
    """Build multiple PC networks with cell subsampling (bootstrap).

    Each network is built on a random subset of cells.  Set
    ``n_samp_cells=None`` to use all cells (single network recommended).

    Parameters
    ----------
    data_df : pd.DataFrame
        genes × cells expression matrix (post-QC).
    n_nets : int
        Number of bootstrap networks.
    n_samp_cells : int or None
        Cells per subsample.  None = all cells.
    n_comp : int
        PC components per gene regression.
    q : float
        Quantile threshold for edge pruning.
    pc_solver : str
        "svd" (default) or "gram" (batched, experimental).
    symmetric : bool
        Force symmetric adjacency.
    scale_scores : bool
        Normalise by max absolute weight.
    random_state : int
        Seed for reproducibility.
    replace : bool
        Sample cells with replacement.
    verbose : bool
        Print progress.

    Returns
    -------
    list of np.ndarray
        Each element is a (n_genes, n_genes) adjacency matrix.
    """
    return list(iter_pc_networks(
        data_df, n_nets, n_samp_cells, n_comp, q, symmetric, scale_scores,
        random_state, replace, verbose, pc_solver,
    ))


def iter_pc_networks(
    data_df: pd.DataFrame,
    n_nets: int = 10,
    n_samp_cells: Optional[int] = 500,
    n_comp: int = N_COMP,
    q: float = Q_THRESH,
    symmetric: bool = False,
    scale_scores: bool = True,
    random_state: int = DEFAULT_RANDOM_SEED,
    replace: bool = True,
    verbose: bool = True,
    pc_solver: str = "svd",
) -> Iterator[np.ndarray]:
    """Yield independent networks for streaming aggregation."""
    if n_nets < 1 or not 0 <= q <= 1:
        raise ValueError("n_nets must be positive and q must be in [0, 1]")
    if not data_df.index.is_unique or data_df.index.hasnans:
        raise ValueError("Gene names must be unique and non-missing")
    gene_names = data_df.index.to_numpy()
    # Draw each random projection in a stable gene order, then undo the
    # permutation on both axes before returning each network.
    order = np.argsort(gene_names)
    reorder = not np.array_equal(order, np.arange(len(order)))
    if reorder:
        inverse = np.argsort(order)
        data_df = data_df.iloc[order]
    n_genes, n_cells = data_df.shape
    rng = np.random.default_rng(random_state)
    use_all = n_samp_cells is None

    if verbose:
        label = "ALL" if use_all else str(n_samp_cells)
        _tlog(f"Building {n_nets} PC networks ({n_genes} genes, {label} cells)")
        if DEVICE.type == "cuda":
            p = torch.cuda.get_device_properties(0)
            print(f"  Device: {DEVICE}  |  {p.name}  |  {p.total_memory/1e9:.1f} GB")

    iterator = range(n_nets)
    if verbose and _HAS_TQDM:
        iterator = tqdm(iterator, desc="  Building PC networks", unit="net")

    for net_i in iterator:
        t0 = time.perf_counter()
        if use_all:
            sample = np.arange(n_cells)
        else:
            sample = rng.choice(n_cells, n_samp_cells, replace=replace)

        data_sub = data_df.iloc[:, sample].values.astype(np.float32)
        net = _make_one_pc_network(
            data_sub,
            n_comp=n_comp, q=q,
            scale_scores=scale_scores, symmetric=symmetric,
            random_state=random_state + net_i, pc_solver=pc_solver,
        )
        if reorder:
            net = net[np.ix_(inverse, inverse)]
        nnz = np.count_nonzero(net)
        elapsed = time.perf_counter() - t0
        if verbose and _HAS_TQDM:
            iterator.set_postfix_str(f"{nnz} edges, {elapsed:.1f}s")
        elif verbose:
            _tlog(f"  Net {net_i+1}/{n_nets}: {nnz} edges, {elapsed:.1f}s")

        yield net
        del net, data_sub


# ─── 3. Tensor Decomposition ─────────────────────────────────────────────────

def tensor_decompose_mean(
    networks: Iterable[np.ndarray],
    gene_names: np.ndarray,
    verbose: bool = True,
) -> pd.DataFrame:
    """Average bootstrap networks into a single WT tensor.

    This is a mean-network approximation without CP fitting or rounding.
    Rows are responses and columns are predictors. Use prepare_wt before KO.
    """
    if verbose:
        _tlog("Averaging networks → WT tensor")
    out = None
    for count, network in enumerate(networks, start=1):
        if network.shape != (len(gene_names), len(gene_names)):
            raise ValueError("Network dimensions must match the gene list")
        if out is None:
            out = np.zeros_like(network, dtype=np.result_type(network, np.float32))
        out += network
        del network
    if out is None:
        raise ValueError("At least one network is required")
    out /= count
    vmax = max(abs(out.min()), abs(out.max()))
    if vmax > 0:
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

def prepare_wt(averaged: pd.DataFrame, strict_lambda: float = 0.0) -> pd.DataFrame:
    """Orient a regression network so each row contains outgoing effects."""
    if not 0 <= strict_lambda <= 1:
        raise ValueError("strict_lambda must be in [0, 1]")
    wt = strict_direction(averaged.to_numpy(), strict_lambda).T.copy()
    np.fill_diagonal(wt, 0)
    return pd.DataFrame(wt, index=averaged.columns, columns=averaged.index)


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

def _directed_modes(x, y, d, tol):
    """Solve the column-degree Laplacian of the two coupled directed graphs."""
    n = len(x)
    mu = 0.9 * (n + (x.sum(dtype=float) + y.sum(dtype=float)) / (2 * n))
    dx = x.sum(axis=0, dtype=float) + n + mu
    dy = y.sum(axis=0, dtype=float) + n + mu
    if n <= 256 or 2 * d >= 2 * n - 1:
        w = np.zeros((2 * n, 2 * n), dtype=float)
        np.subtract(-1., x, out=w[:n, :n], dtype=float)
        np.subtract(-1., y, out=w[n:, n:], dtype=float)
        idx = np.arange(n)
        w[idx, idx + n] = w[idx + n, idx] = -mu
        w[idx, idx] += dx
        w[idx + n, idx + n] += dy
        values, vectors = linalg.eig(w, overwrite_a=True)
    else:
        # Apply the all-ones blocks by summation. Only the original networks
        # need storage, even though the coupled Laplacian is dense.
        def compact(a):
            return sparse.csr_matrix(a) if np.count_nonzero(a) < a.size / 4 else a

        x, y = compact(x), compact(y)

        def matvec(v):
            a, b = v[:n], v[n:]
            return np.concatenate((dx * a - x @ a - a.sum() - mu * b,
                                   dy * b - y @ b - b.sum() - mu * a))

        op = sparse.linalg.LinearOperator((2*n, 2*n), matvec=matvec, dtype=float)
        values, vectors = sparse.linalg.eigs(
            op, k=max(2*d, 4), which="SR", v0=np.random.default_rng(0).normal(size=2*n),
            tol=1e-13,
        )
    keep = np.flatnonzero(values.real > tol)
    if len(keep) < d:
        raise ValueError("Insufficient nonzero eigenvalues for requested dimension")
    modes = keep[np.argsort(values.real[keep], kind="stable")[:d]]
    # Keep complex modes intact. Euclidean norms are invariant to their phase.
    return np.real_if_close(vectors[:, modes])


def manifold_alignment(
    X_df: pd.DataFrame,
    Y_df: pd.DataFrame,
    d: int = MA_DIM,
    tol: float = 1e-8,
    verbose: bool = True,
) -> pd.DataFrame:
    """Align WT and KO using right eigenvectors of a directed Laplacian.

    Returns X_ rows followed by Y_ rows in input gene order. Identical
    networks get an exact zero-displacement embedding. Complex eigenmodes
    may yield complex coordinates, with real distances in all cases.
    """
    for frame in (X_df, Y_df):
        if (not frame.index.is_unique or not frame.columns.is_unique
                or set(frame.index) != set(frame.columns)):
            raise ValueError("Expected a square network with unique matching gene labels")
    shared = X_df.index.intersection(Y_df.index, sort=False)
    n = len(shared)
    if not n or not 1 <= d < 2*n or tol < 0:
        raise ValueError("Require shared genes, 1 <= d < 2*n and nonnegative tol")
    # Canonical ordering also resolves solver choices within tied eigenspaces.
    genes = shared.sort_values()
    x = X_df.loc[genes, genes].to_numpy()
    y = Y_df.loc[genes, genes].to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Network weights must be finite")
    if np.array_equal(x, y):
        warnings.warn("WT and KO are identical; no effective perturbation", stacklevel=2)
        embedding = np.zeros((2*n, d))
    else:
        if verbose:
            _tlog(f"Directed eigensolve ({2*n}×{2*n}) on CPU")
        embedding = _directed_modes(x, y, d, tol)
    order = genes.get_indexer(shared)
    return pd.DataFrame(
        embedding[np.r_[order, order+n]],
        index=[f"{side}_{g}" for side in ("X", "Y") for g in shared],
        columns=[f"NLMA_{i+1}" for i in range(d)],
    )


# ─── 7. Differential Regulation ─────────────────────────────────────────────

def differential_regulation(
    ma_df: pd.DataFrame,
    n_ko_genes: int = 1,
    ko_genes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute differential regulation scores from manifold alignment.

    Parameters
    ----------
    ma_df : pd.DataFrame
        Output of :func:`manifold_alignment`.
    n_ko_genes : int
        Number of knocked-out genes (fallback rank-based exclusion).
    ko_genes : list of str or None
        Names of knocked-out genes.  When provided, these genes are
        excluded from the FC baseline by identity (not rank).

    Returns
    -------
    pd.DataFrame
        Columns: Gene, Distance, boxcox_transformed_distance, Z, FC,
        p-value, adjusted_p-value.  Sorted by p-value ascending.
    """
    all_names = ma_df.index.to_list()
    gene_names = [g[2:] for g in all_names if g.startswith("X_")]
    n = len(gene_names)

    expected_labels = [f"{side}_{gene}" for side in ("X", "Y") for gene in gene_names]
    if not n or all_names != expected_labels or not ma_df.index.is_unique:
        raise ValueError("Expected paired X_ and Y_ genes in the same order")
    coords = ma_df.to_numpy()
    if not coords.shape[1] or not np.isfinite(coords).all():
        raise ValueError("Embedding must contain finite coordinates")
    d_metrics = np.linalg.norm(coords[:n] - coords[n:], axis=1).astype(float)

    # scTenifoldKnk uses a 1000-point profile likelihood grid and the
    # absolute fitted power, with untransformed distances when zeros occur.
    t_d = d_metrics.copy()
    if d_metrics.min() > 0 and np.ptp(d_metrics) > 0:
        log_d = np.log(d_metrics)
        log_d -= log_d.mean()
        grid = np.linspace(-2, 2, 1000)
        # Evaluate in blocks to bound peak memory on large gene sets.
        variances = np.concatenate([
            np.var(np.expm1(block[:, None] * log_d) / block[:, None], axis=1)
            for block in np.array_split(grid, 20)
        ])
        t_d = d_metrics ** abs(grid[variances.argmin()])
    std_ = t_d.std(ddof=1) if n > 1 else 0.0
    z = np.zeros_like(t_d) if std_ == 0 else (t_d - t_d.mean()) / std_

    if ko_genes is not None:
        ko_set = set(ko_genes)
        if not ko_set.issubset(gene_names):
            raise ValueError("Unknown KO gene in embedding")
        non_ko_mask = np.array([g not in ko_set for g in gene_names])
    else:
        sorted_idx = np.argsort(d_metrics)[::-1]
        non_ko_mask = np.ones(n, dtype=bool)
        non_ko_mask[sorted_idx[:n_ko_genes]] = False

    non_ko_d = d_metrics[non_ko_mask]
    if not len(non_ko_d):
        raise ValueError("At least one non-KO gene is required")
    expected = np.mean(non_ko_d ** 2)
    FC = d_metrics ** 2 / expected if expected > 0 else np.zeros_like(d_metrics)

    p_vals = stats.chi2.sf(FC, df=1)
    noise = np.sqrt(np.finfo(float).eps) * np.max(np.abs(coords))
    p_vals[d_metrics <= noise] = 1.0
    p_adj = cal_fdr(p_vals)

    result = pd.DataFrame({
        "Gene": gene_names,
        "Distance": d_metrics,
        "boxcox_transformed_distance": t_d,
        "Z": z,
        "FC": FC,
        "p-value": p_vals,
        "adjusted_p-value": p_adj,
    })
    return result.sort_values(["p-value", "Gene"], ignore_index=True)


# ─── High-level API ──────────────────────────────────────────────────────────

class scTenifoldKnkCUDA:
    """Single-sample virtual-knockout workflow (CUDA-accelerated).

    Parameters
    ----------
    data : pd.DataFrame
        genes × cells expression matrix.
    ko_genes : str or list of str
        Gene name(s) to knock out.
    n_nets : int
        Number of bootstrap PC networks.
    n_samp_cells : int or None
        Cells per subsample (None = all cells).
    n_comp : int
        PC components per gene regression.
    q : float
        Quantile threshold for edge pruning.
    pc_solver : str
        "svd" (default) or "gram" (batched, experimental).
    strict_lambda : float
        Direction pruning strength (0 = off).
    ma_dim : int
        Manifold alignment dimension.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        ko_genes: List[str],
        n_nets: int = 10,
        n_samp_cells: Optional[int] = 500,
        n_comp: int = N_COMP,
        q: float = Q_THRESH,
        strict_lambda: float = STRICT_LAMBDA,
        ma_dim: int = MA_DIM,
        random_state: int = DEFAULT_RANDOM_SEED,
        qc_kws: Optional[dict] = None,
        pc_solver: str = "svd",
    ):
        if not data.index.is_unique or data.index.hasnans:
            raise ValueError("Gene symbols must be unique and non-missing")
        self.data = data.copy(deep=False)
        self.data.index = self.data.index.astype(str)
        if not self.data.index.is_unique:
            raise ValueError("Gene symbols must be unique after conversion to strings")
        self.ko_genes = ko_genes if isinstance(ko_genes, list) else [ko_genes]
        if not self.ko_genes:
            raise ValueError("At least one KO gene is required")
        self.n_nets = n_nets
        self.n_samp_cells = n_samp_cells
        self.n_comp = n_comp
        self.pc_solver = pc_solver
        self.q = q
        self.strict_lambda = strict_lambda
        self.ma_dim = ma_dim
        self.random_state = random_state
        self.qc_kws = qc_kws or {}

        # Intermediate results
        self.qc_data: Optional[pd.DataFrame] = None
        self.networks: Optional[List[np.ndarray]] = None
        self.wt_tensor: Optional[pd.DataFrame] = None
        self.ko_tensor: Optional[pd.DataFrame] = None
        self.ma_result: Optional[pd.DataFrame] = None
        self.d_reg: Optional[pd.DataFrame] = None

    def run(self) -> pd.DataFrame:
        """Execute the full pipeline and return differential regulation table."""
        t_total = time.perf_counter()

        # 1. QC
        _tlog("Step 1/6: Quality Control")
        t0 = time.perf_counter()
        self.qc_data = run_qc(self.data, **self.qc_kws)
        _tlog(f"  → {self.qc_data.shape[0]} genes × {self.qc_data.shape[1]} cells "
              f"({time.perf_counter()-t0:.1f}s)")

        # Verify KO genes survived QC
        missing = [g for g in self.ko_genes if g not in self.qc_data.index]
        if missing:
            raise ValueError(f"KO genes not found after QC: {missing}")

        # 2. PC networks
        _tlog(f"Step 2/6: PC Network Construction ({DEVICE}, {self.pc_solver})")
        t0 = time.perf_counter()
        networks = iter_pc_networks(
            self.qc_data,
            n_nets=self.n_nets,
            n_samp_cells=self.n_samp_cells,
            n_comp=self.n_comp, pc_solver=self.pc_solver,
            q=self.q,
            random_state=self.random_state,
        )
        # 3. Consume one network at a time, without retaining the entire stack.
        _tlog("Step 3/6: Streaming network average")
        self.wt_tensor = tensor_decompose_mean(networks, self.qc_data.index.to_numpy())
        self.wt_tensor = prepare_wt(self.wt_tensor, self.strict_lambda)
        _tlog(f"  → WT tensor {self.wt_tensor.shape} ({time.perf_counter()-t0:.1f}s)")

        # 4. Knockout
        _tlog(f"Step 4/6: Virtual Knockout of {self.ko_genes}")
        t0 = time.perf_counter()
        self.ko_tensor = virtual_knockout(self.wt_tensor, self.ko_genes)
        _tlog(f"  → KO tensor {self.ko_tensor.shape} ({time.perf_counter()-t0:.1f}s)")

        # 5. Manifold alignment
        _tlog("Step 5/6: Directed manifold alignment (CPU)")
        t0 = time.perf_counter()
        self.ma_result = manifold_alignment(
            self.wt_tensor, self.ko_tensor, d=self.ma_dim
        )
        _tlog(f"  → {self.ma_result.shape} ({time.perf_counter()-t0:.1f}s)")

        # 6. Differential regulation
        _tlog("Step 6/6: Differential Regulation")
        t0 = time.perf_counter()
        self.d_reg = differential_regulation(
            self.ma_result,
            n_ko_genes=len(self.ko_genes),
            ko_genes=self.ko_genes,
        )
        _tlog(f"  → {self.d_reg.shape[0]} genes tested ({time.perf_counter()-t0:.1f}s)")

        _tlog(f"Total: {time.perf_counter()-t_total:.1f}s")
        return self.d_reg
