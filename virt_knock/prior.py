"""Prior gene regulatory network support (``pcNet(priorNetwork=...)``).

A prior network is a two-column table of ``regulators`` and ``targets``.  As in
scTenifoldNet 1.4.3, an edge listed in the prior keeps its regression weight
even when the ``q`` quantile filter would remove it, and an edge listed more
than once has its weight multiplied by the number of times it is listed.  The
prior has no effect when edge filtering is disabled (``q <= 0`` or ``q >= 1``).

``scTenifoldNet`` stores a prior edge ``(regulators = r, targets = t)`` at
``network[r, t]`` even though the PC network rows are target genes; this module
reproduces that behaviour exactly (verified against the R source).
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "PriorEdges",
    "parse_prior_edges",
    "restrict_prior_edges",
    "apply_prior_edges",
    "build_prior_matrix",
    "apply_prior_filter",
    "read_prior_network",
]

_HEADER_TOKENS = frozenset({
    "",
    "regulator",
    "regulators",
    "target",
    "targets",
    "tf",
    "source",
    "from",
    "to",
})


@dataclass(frozen=True)
class PriorEdges:
    """Compact coordinate list of prior edge multiplicities."""

    n_genes: int
    rows: np.ndarray
    cols: np.ndarray
    counts: np.ndarray


def _as_two_columns(prior_network: Any) -> pd.DataFrame:
    """Coerce a prior network to a two-column DataFrame."""
    if isinstance(prior_network, pd.DataFrame):
        frame = prior_network.copy()
    elif isinstance(prior_network, dict):
        if len(prior_network) != 2:
            raise ValueError(
                "prior_network must have exactly two columns: regulators, targets"
            )
        frame = pd.DataFrame(prior_network)
    else:
        try:
            frame = pd.DataFrame(prior_network)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(
                "prior_network must be a two-column table of regulators and "
                f"targets; got {type(prior_network).__name__}"
            ) from exc
    if frame.shape[1] != 2:
        raise ValueError(
            "prior_network must have exactly two columns: regulators, targets "
            f"(got {frame.shape[1]})"
        )
    return frame


def parse_prior_edges(
    prior_network: Any,
    gene_names: Optional[Sequence],
) -> PriorEdges:
    """Parse ``prior_network`` once into sparse ``(row, col, count)`` arrays."""
    if isinstance(prior_network, PriorEdges):
        if gene_names is not None and prior_network.n_genes != len(gene_names):
            raise ValueError(
                f"Cached PriorEdges has {prior_network.n_genes} genes, "
                f"expected {len(gene_names)}"
            )
        return prior_network
    if gene_names is None:
        raise ValueError("gene names are required when a prior network is supplied")

    frame = _as_two_columns(prior_network)
    names = [str(g) for g in gene_names]
    position = {gene: index for index, gene in enumerate(names)}
    n_genes = len(names)

    tallies: dict[tuple[int, int], float] = {}
    for regulator, target in zip(frame.iloc[:, 0], frame.iloc[:, 1]):
        if pd.isna(regulator) or pd.isna(target):
            continue
        r_idx = position.get(str(regulator))
        if r_idx is None:
            continue
        t_idx = position.get(str(target))
        if t_idx is None:
            continue
        key = (r_idx, t_idx)
        tallies[key] = tallies.get(key, 0.0) + 1.0

    if not tallies:
        empty_i = np.empty(0, dtype=np.int64)
        return PriorEdges(n_genes, empty_i, empty_i, np.empty(0, dtype=np.float64))

    rows = np.fromiter((k[0] for k in tallies), dtype=np.int64, count=len(tallies))
    cols = np.fromiter((k[1] for k in tallies), dtype=np.int64, count=len(tallies))
    counts = np.fromiter(tallies.values(), dtype=np.float64, count=len(tallies))
    return PriorEdges(n_genes, rows, cols, counts)


def restrict_prior_edges(edges: PriorEdges, used: np.ndarray) -> PriorEdges:
    """Restrict ``edges`` to the non-constant gene mask ``used``."""
    used = np.asarray(used, dtype=bool)
    if used.ndim != 1 or used.size != edges.n_genes:
        raise ValueError("'used' mask does not match prior network gene count")
    keep_idx = np.flatnonzero(used)
    n_used = int(keep_idx.size)
    if edges.rows.size == 0 or n_used == edges.n_genes:
        return PriorEdges(n_used, edges.rows, edges.cols, edges.counts)
    remap = np.full(edges.n_genes, -1, dtype=np.int64)
    remap[keep_idx] = np.arange(n_used, dtype=np.int64)
    new_rows = remap[edges.rows]
    new_cols = remap[edges.cols]
    valid = (new_rows >= 0) & (new_cols >= 0)
    return PriorEdges(
        n_used,
        new_rows[valid],
        new_cols[valid],
        edges.counts[valid],
    )


def apply_prior_edges(
    network: np.ndarray,
    q: float,
    prior_edges: Optional[PriorEdges],
) -> np.ndarray:
    """Apply the ``q`` filter while preserving sparse ``prior_edges`` weights."""
    network = np.asarray(network, dtype=np.float64)
    if not (0.0 < float(q) < 1.0):
        return network
    saved_rows = saved_cols = saved_weights = None
    if prior_edges is not None:
        if (prior_edges.n_genes, prior_edges.n_genes) != network.shape:
            raise ValueError(
                f"prior_edges dimension ({prior_edges.n_genes}) does not match "
                f"network shape {network.shape}"
            )
        if prior_edges.rows.size > 0:
            weights = prior_edges.counts * network[prior_edges.rows, prior_edges.cols]
            nz = weights != 0.0
            if np.any(nz):
                saved_rows = prior_edges.rows[nz]
                saved_cols = prior_edges.cols[nz]
                saved_weights = weights[nz]
    abs_network = np.abs(network)
    threshold = np.nanquantile(abs_network, float(q))
    network[abs_network < threshold] = 0.0
    if saved_weights is not None:
        network[saved_rows, saved_cols] = saved_weights
    return network


def build_prior_matrix(
    prior_network: Any,
    gene_names: Sequence,
    used: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dense count matrix of prior edges, in the network's gene order.

    Parameters
    ----------
    prior_network : DataFrame, dict, PriorEdges or array-like
        Two columns: regulators and targets.  Header names are ignored; the
        first column is the regulator and the second the target.
    gene_names : sequence
        Gene order of the network rows/columns.
    used : np.ndarray of bool, optional
        Mask of non-constant genes (see ``pcNet``); the returned matrix is
        restricted to these genes, in their original relative order.

    Returns
    -------
    np.ndarray
        ``(n_genes, n_genes)`` float64 matrix with the number of times each
        prior edge occurs.  Edges with unknown gene names are ignored, as in R.
    """
    edges = parse_prior_edges(prior_network, gene_names)
    if used is not None:
        edges = restrict_prior_edges(edges, used)
    counts = np.zeros((edges.n_genes, edges.n_genes), dtype=np.float64)
    if edges.rows.size > 0:
        counts[edges.rows, edges.cols] = edges.counts
    return counts


def apply_prior_filter(
    network: np.ndarray,
    q: float,
    prior_counts: Optional[np.ndarray],
) -> np.ndarray:
    """Apply the ``q`` edge filter while keeping edges from the prior network.

    Mirrors ``scTenifoldNet::.pcNetFilterEdges``: the prior products are taken
    *before* filtering, then restored afterwards.  The filter is only applied
    for ``0 < q < 1``; with ``q`` outside that range the network is returned
    unchanged (the prior has no effect, as in R).
    """
    if isinstance(prior_counts, PriorEdges):
        return apply_prior_edges(network, q, prior_counts)
    network = np.asarray(network, dtype=np.float64)
    if not (0.0 < float(q) < 1.0):
        return network
    prior_weight = None
    if prior_counts is not None:
        prior_counts = np.asarray(prior_counts, dtype=np.float64)
        if prior_counts.shape != network.shape:
            raise ValueError(
                "prior_counts and network must have the same shape "
                f"(got {prior_counts.shape} vs {network.shape})"
            )
        prior_weight = prior_counts * network
    abs_network = np.abs(network)
    threshold = np.nanquantile(abs_network, float(q))  # R type-7 quantile
    network[abs_network < threshold] = 0.0
    if prior_weight is not None:
        restore = prior_weight != 0.0
        network[restore] = prior_weight[restore]
    return network


def read_prior_network(path: str, sep: str = ",") -> pd.DataFrame:
    """Read a two-column prior network from ``path`` (with or without header).

    Returns a DataFrame with columns ``regulators`` and ``targets``.
    """
    try:
        first = pd.read_csv(path, sep=sep, header=None, nrows=2)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("prior-network file is empty") from exc
    if first.empty or first.shape[1] < 2:
        raise ValueError(
            "prior-network file must have two columns: regulators, targets"
        )
    first_row = [
        "" if pd.isna(v) else str(v).strip().lower()
        for v in first.iloc[0, :2]
    ]
    has_header = all(v in _HEADER_TOKENS for v in first_row) or any(
        v in {"regulator", "regulators", "target", "targets"} for v in first_row
    )
    frame = pd.read_csv(path, sep=sep, header=0 if has_header else None,
                        usecols=[0, 1])
    frame.columns = ["regulators", "targets"]
    frame = frame.dropna()
    frame["regulators"] = frame["regulators"].astype(str)
    frame["targets"] = frame["targets"].astype(str)
    return frame
