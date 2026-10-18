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

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["build_prior_matrix", "apply_prior_filter", "read_prior_network"]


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


def build_prior_matrix(
    prior_network: Any,
    gene_names: Sequence,
    used: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dense count matrix of prior edges, in the network's gene order.

    Parameters
    ----------
    prior_network : DataFrame, dict or array-like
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
    frame = _as_two_columns(prior_network)
    names = [str(g) for g in gene_names]
    position = {gene: index for index, gene in enumerate(names)}
    n_genes = len(names)
    counts = np.zeros((n_genes, n_genes), dtype=np.float64)
    regulators = frame.iloc[:, 0]
    targets = frame.iloc[:, 1]
    for regulator, target in zip(regulators, targets):
        r, t = str(regulator), str(target)
        if r in position and t in position:
            counts[position[r], position[t]] += 1.0
    if used is not None:
        used = np.asarray(used, dtype=bool)
        index = np.flatnonzero(used)
        counts = counts[np.ix_(index, index)]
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
    first = pd.read_csv(path, sep=sep, header=None, nrows=2)
    if first.shape[1] < 2:
        raise ValueError(
            "prior-network file must have two columns: regulators, targets"
        )
    first_row = [str(v).strip().lower() for v in first.iloc[0, :2]]
    has_header = any(
        "regulator" in value or "target" in value or value == ""
        for value in first_row
    )
    frame = pd.read_csv(path, sep=sep, header=0 if has_header else None,
                        usecols=[0, 1])
    frame.columns = ["regulators", "targets"]
    frame = frame.dropna()
    frame["regulators"] = frame["regulators"].astype(str)
    frame["targets"] = frame["targets"].astype(str)
    return frame
