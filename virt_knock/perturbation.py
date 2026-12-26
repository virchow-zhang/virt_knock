"""Map of transcriptome-wide perturbation profiles.

Python port of ``scTenifoldKnk`` 2.0.0 (R) ``R/perturbationMap.R``::

    perturbationMap(X, signature, genes = NULL, layout = c("signature", "pca"),
                    nLabels = 10, plot = TRUE)

Places every virtual knockout of a transcriptome-wide run of
:func:`~virt_knock.core.scTenifoldKnkCUDA` / ``scTenifoldKnk`` on a
two-dimensional map together with a reference expression signature (e.g. disease
vs control log fold changes) and highlights the genes whose knockout reproduces
it.

Each knockout is described by its *signed perturbation profile*: the rank of the
perturbation distance of every gene, scaled to ``(0, 1]`` and multiplied by the
predicted direction (``+1`` up, ``-1`` down).  The similarity of a profile to the
signature is the cosine between both over the genes they share; the knocked-out
gene itself is left out of its own profile.

Reference
---------
scTenifoldKnk 2.0.0, ``R/perturbationMap.R`` (function ``perturbationMap`` and
its helper ``placeLabels``).  The numerical semantics are ported exactly; the
label placement is a simplified matplotlib version (see ``_plot_map``).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata

__all__ = ["TranscriptomeWideResult", "perturbation_map"]

#: Accepted values of the ``layout`` argument.
_LAYOUTS = ("signature", "pca")

#: Columns of the returned data frame, in order.
OUTPUT_COLUMNS = ["gene", "similarity", "rank", "percentile", "x", "y"]

#: Minimum number of genes shared between the signature and the network.
_MIN_SHARED_GENES = 10

#: Minimum number of knockouts with a non-zero profile.
_MIN_KNOCKOUTS = 3


# ─── Input coercion ──────────────────────────────────────────────────────────


def _coerce_distances(distances: Any) -> pd.DataFrame:
    """Validate the perturbation-distance matrix (knockouts x genes)."""
    if distances is None:
        raise ValueError(
            "distances must be provided: the result of "
            "scTenifoldKnk(transcriptomeWide=True) contains 'perturbationDistances' "
            "(the 'distances' field of TranscriptomeWideResult)"
        )
    if not isinstance(distances, pd.DataFrame):
        raise TypeError(
            "distances must be a pandas DataFrame with knockouts as rows and "
            f"genes as columns, not {type(distances).__name__}. Construct one with "
            "pd.DataFrame(distances, index=knockouts, columns=genes)."
        )
    if distances.ndim != 2:
        raise ValueError("distances must be a two-dimensional DataFrame")
    try:
        distances.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(
            "distances must be numeric (non-numeric values found)"
        ) from exc
    return distances


def _coerce_directions(directions: Any, distances: pd.DataFrame) -> np.ndarray:
    """Validate directions and align them to ``distances``' rows and columns."""
    if directions is None:
        raise ValueError(
            "directions must be provided: run the pipeline with dr_direction=True "
            "to obtain 'perturbationDirections' (the 'directions' field of "
            "TranscriptomeWideResult)"
        )

    if isinstance(directions, pd.DataFrame):
        row_set = set(directions.index)
        col_set = set(directions.columns)
        missing_rows = [g for g in distances.index if g not in row_set]
        missing_cols = [g for g in distances.columns if g not in col_set]
        if missing_rows or missing_cols:
            missing = missing_rows + missing_cols
            raise ValueError(
                "directions do not cover every knockout (row) and gene (column) "
                f"of distances; missing: {', '.join(map(str, missing))}"
            )
        try:
            aligned = directions.reindex(
                index=distances.index, columns=distances.columns
            )
        except (ValueError, KeyError, TypeError) as exc:  # pragma: no cover
            raise ValueError(
                "directions could not be aligned to distances (duplicate or "
                "incompatible labels)"
            ) from exc
        values = aligned.to_numpy(dtype=float)
    else:
        values = np.asarray(directions, dtype=float)
        if values.shape != distances.shape:
            raise ValueError(
                "directions must have the same shape as distances "
                f"(got {values.shape}, expected {distances.shape})"
            )

    values = np.array(values, dtype=float, copy=True)
    values[np.isnan(values)] = 0.0
    return values


def _is_unnamed_index(index: pd.Index) -> bool:
    """True for the default ``0..n-1`` index of an unnamed vector."""
    return (
        isinstance(index, pd.RangeIndex)
        and index.start == 0
        and index.step == 1
    )


def _coerce_signature(signature: Any) -> pd.Series:
    """Validate the reference signature and return it as a float Series.

    Accepts a :class:`pandas.Series` (recommended), a mapping of gene -> value,
    or any named vector.  Plain lists/arrays carry no gene names and are
    rejected, mirroring R's ``names(signature)`` requirement.
    """
    if isinstance(signature, pd.Series):
        sig = signature
        unnamed = _is_unnamed_index(sig.index)
    elif isinstance(signature, MappingABC):
        sig = pd.Series(dict(signature))
        unnamed = False
    else:
        raise ValueError(
            "signature must be a named numeric vector, e.g. a pandas Series with "
            "gene identifiers as index (got "
            f"{type(signature).__name__} without names)"
        )

    if unnamed:
        raise ValueError(
            "signature must be a named numeric vector: its index must contain the "
            "gene identifiers (a default RangeIndex carries no names)"
        )

    try:
        sig = pd.to_numeric(sig, errors="raise").astype(float)
    except (TypeError, ValueError):
        raise ValueError(
            "signature must be a named numeric vector of finite values"
        ) from None

    if sig.index.has_duplicates:
        # R name-indexing selects the first occurrence of duplicated names.
        sig = sig[~sig.index.duplicated(keep="first")]
    return sig


# ─── Core profile / similarity math ─────────────────────────────────────────


def _signed_profiles(distances: pd.DataFrame, directions: np.ndarray) -> np.ndarray:
    """Signed perturbation profiles ``P`` (knockouts x genes).

    ``P = rank(D, ties = "average") / n_genes * directions``, with ``NA``/``NaN``
    distances set to zero and the ``(knockout, own gene)`` entry zeroed.
    """
    D = distances.to_numpy(dtype=float, copy=True)
    D[np.isnan(D)] = 0.0
    n_genes = D.shape[1]
    if n_genes == 0:
        raise ValueError("distances has no gene columns")
    ranks = rankdata(D, axis=1, method="average") / float(n_genes)
    P = ranks * directions

    # A knockout's own gene is left out of its profile (first match, like R).
    gene_column = {}
    for j, gene in enumerate(distances.columns):
        gene_column.setdefault(gene, j)
    for i, gene in enumerate(distances.index):
        j = gene_column.get(gene)
        if j is not None:
            P[i, j] = 0.0
    return P


def _shared_genes(distances: pd.DataFrame, signature: pd.Series) -> List[str]:
    """Signature genes with a finite value, in the network's column order."""
    finite = np.isfinite(signature.to_numpy(dtype=float))
    names = set(signature.index[finite])
    shared: List[str] = []
    seen = set()
    for gene in distances.columns:
        if gene in names and gene not in seen:
            shared.append(gene)
            seen.add(gene)
    return shared


def _similarity_layout(P: np.ndarray, nP: np.ndarray, s: np.ndarray) -> np.ndarray:
    """y coordinate: main axis of the profiles orthogonal to the signature."""
    u = s / np.sqrt(np.sum(s ** 2))
    R = P / nP[:, None]
    R = R - np.outer(R @ u, u)
    R = R - R.mean(axis=0, keepdims=True)
    try:
        U, _, _ = np.linalg.svd(R, full_matrices=False)
        return U[:, 0]
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return np.zeros(R.shape[0])


def _pca_layout(
    P: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Principal components of the profiles and the projected signature.

    Returns ``(xy, signature_projection)`` where ``xy`` is
    ``u[:, :2] * d[:2]`` and the signature projection is scaled so that its norm
    equals the 99th percentile of the knockout radii (as in R).
    """
    center = P.mean(axis=0)
    try:
        U, d, Vt = np.linalg.svd(P - center, full_matrices=False)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return np.zeros((P.shape[0], 2)), np.zeros(2)

    n_components = min(2, U.shape[1])
    xy = U[:, :n_components] * d[:n_components]
    if n_components < 2:
        xy = np.column_stack([xy, np.zeros(P.shape[0])])
    else:
        xy = xy[:, :2]

    sig_xy = (s - center) @ Vt[:n_components, :].T
    if n_components < 2:
        sig_xy = np.concatenate([sig_xy, np.zeros(2 - n_components)])

    radius = np.percentile(np.sqrt(np.sum(xy ** 2, axis=1)), 99.0)
    norm = float(np.sqrt(np.sum(sig_xy ** 2)))
    if norm > 0:
        sig_xy = sig_xy / norm * radius
    else:  # pragma: no cover - degenerate signature lying on the centre
        sig_xy = np.zeros(2)
    return xy, sig_xy


def _validate_genes_argument(genes: Any) -> List[str]:
    """Normalise the highlight-gene argument to a de-duplicated list of strings."""
    if genes is None:
        return []
    if isinstance(genes, str):
        return [genes]
    # R's setdiff() removes duplicates; keep the first occurrence order.
    return list(dict.fromkeys(str(g) for g in genes))


# ─── Plotting (matplotlib imported lazily) ──────────────────────────────────


def _legend_corner(
    out: pd.DataFrame,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    labelled: Sequence[str],
) -> str:
    """Corner with the fewest (weighted) knockouts, as in the R legend code."""
    x = out["x"].to_numpy(dtype=float)
    y = out["y"].to_numpy(dtype=float)
    left = x < (x_limits[0] + x_limits[1]) / 2.0
    low = y < (y_limits[0] + y_limits[1]) / 2.0
    weight = np.ones(out.shape[0], dtype=float)
    if labelled:
        weight[out["gene"].isin(set(labelled)).to_numpy()] = 101.0
    scores = {
        "upper left": weight[left & ~low].sum(),
        "upper right": weight[~left & ~low].sum(),
        "lower left": weight[left & low].sum(),
        "lower right": weight[~left & low].sum(),
    }
    return min(scores, key=scores.get)


def _plot_map(
    out: pd.DataFrame,
    layout: str,
    highlighted: Sequence[str],
    n_labels: int,
    ax: Any,
    save_path: Any,
    signature_projection: Optional[np.ndarray],
) -> None:
    """Draw the perturbation map (matplotlib is imported here, lazily)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
    else:
        fig = ax.figure

    x = out["x"].to_numpy(dtype=float)
    y = out["y"].to_numpy(dtype=float)
    similarity = out["similarity"].to_numpy(dtype=float)
    genes = out["gene"].tolist()
    highlight_set = set(highlighted)
    highlighted_present = [g for g in highlighted if g in set(genes)]

    # Colours: diverging blue (opposes the signature) to red (reproduces it).
    cmap = plt.get_cmap("RdBu_r")
    limit = float(np.max(np.abs(similarity))) if similarity.size else 0.0
    if limit > 0:
        colors = cmap(Normalize(vmin=-limit, vmax=limit)(similarity))
    else:  # pragma: no cover - all-zero similarities
        colors = np.tile(np.array([0.5, 0.5, 0.5, 1.0]), (len(similarity), 1))

    ax.scatter(x, y, s=36, c=colors, marker="o", linewidths=0, zorder=3)

    x_values = list(x)
    y_values = list(y)
    if layout == "pca" and signature_projection is not None:
        x_values.append(float(signature_projection[0]))
        y_values.append(float(signature_projection[1]))
    x_limits = (min(x_values), max(x_values))
    y_limits = (min(y_values), max(y_values))
    if x_limits[0] == x_limits[1]:  # pragma: no cover - degenerate layout
        x_limits = (x_limits[0] - 0.5, x_limits[1] + 0.5)
    if y_limits[0] == y_limits[1]:  # pragma: no cover - degenerate layout
        y_limits = (y_limits[0] - 0.5, y_limits[1] + 0.5)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)

    # Highlighted (e.g. known causal) genes are circled.
    if highlighted_present:
        positions = [genes.index(g) for g in highlighted_present]
        ax.scatter(
            x[positions], y[positions], s=120, facecolors="none",
            edgecolors="black", linewidths=1.5, zorder=4,
        )

    if layout == "pca" and signature_projection is not None:
        ax.scatter(
            [float(signature_projection[0])], [float(signature_projection[1])],
            s=80, marker="D", facecolors="gold", edgecolors="black", zorder=5,
        )

    # Labels: highlighted genes first, then the most similar knockouts, then
    # the signature.  The R implementation nudges labels apart with
    # placeLabels(); here a small fixed offset is used.
    top_labels = [
        g for g in genes[: min(n_labels, len(genes))] if g not in highlight_set
    ]
    for gene in highlighted_present:
        i = genes.index(gene)
        ax.annotate(
            gene, (x[i], y[i]), xytext=(5, 4), textcoords="offset points",
            fontsize=8, fontweight="bold", zorder=6,
        )
    for gene in top_labels:
        i = genes.index(gene)
        ax.annotate(
            gene, (x[i], y[i]), xytext=(4, 3), textcoords="offset points",
            fontsize=6.5, color="0.2", zorder=6,
        )
    if layout == "pca" and signature_projection is not None:
        ax.annotate(
            "signature",
            (float(signature_projection[0]), float(signature_projection[1])),
            xytext=(6, 5), textcoords="offset points",
            fontsize=8, fontweight="bold", zorder=6,
        )

    if layout == "signature":
        ax.axvline(0.0, linestyle="--", color="grey", linewidth=0.8, zorder=1)
        ax.set_xlabel("Similarity to the signature (cosine)")
        ax.set_ylabel("Main axis of the remaining variation")
    else:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    ax.set_title("Perturbation map")

    # Legend in the corner with the fewest knockouts, avoiding labelled ones.
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=6,
            markerfacecolor=cmap(1.0), markeredgecolor="none",
            label="Reproduces the signature",
        ),
        Line2D(
            [], [], marker="o", linestyle="none", markersize=6,
            markerfacecolor=cmap(0.0), markeredgecolor="none",
            label="Opposes the signature",
        ),
    ]
    if highlighted_present:
        handles.append(
            Line2D(
                [], [], marker="o", linestyle="none", markersize=8,
                markerfacecolor="none", markeredgecolor="black",
                label="Highlighted genes",
            )
        )
    labelled = list(highlighted_present) + top_labels
    ax.legend(
        handles=handles,
        loc=_legend_corner(out, x_limits, y_limits, labelled),
        frameon=False,
        fontsize=7,
    )

    if save_path is not None:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")


# ─── Public API ─────────────────────────────────────────────────────────────


def perturbation_map(
    distances: pd.DataFrame,
    directions: Optional[pd.DataFrame],
    signature: Union[pd.Series, Mapping[str, float]],
    genes: Optional[Union[str, Sequence[str]]] = None,
    layout: str = "signature",
    n_labels: int = 10,
    plot: bool = True,
    ax: Any = None,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Map transcriptome-wide perturbation profiles against a signature.

    Parameters
    ----------
    distances : pandas.DataFrame
        Perturbation distances, knockouts as rows and genes as columns
        (``perturbationDistances`` of a transcriptome-wide run).
    directions : pandas.DataFrame or ndarray
        Predicted direction of each gene for each knockout (+1 up, -1 down,
        0 undetermined; ``perturbationDirections``).  A ``None`` value is
        rejected, because signed profiles are meaningless without directions.
    signature : pandas.Series or mapping
        Named numeric signature, e.g. disease-vs-control log fold changes in the
        same cell type.  Names must match the network's gene identifiers.
    genes : str or sequence of str, optional
        Genes to highlight (e.g. known causal genes).  Default: none.
    layout : {"signature", "pca"}
        ``"signature"`` (default) places each knockout by its similarity to the
        signature (x) and by the main axis of the remaining profile variation
        (y).  ``"pca"`` uses the first two principal components of the profiles
        and projects the signature into the same space.
    n_labels : int
        Number of most-similar knockouts to label, in addition to ``genes``.
    plot : bool
        If True (default), draw the map.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.  When omitted a new figure is created; the caller owns
        its lifecycle (``matplotlib.pyplot.close``).
    save_path : str or path-like, optional
        Save the drawn map as a PNG image.  Requires ``plot=True``.

    Returns
    -------
    pandas.DataFrame
        One row per knockout, sorted by decreasing similarity: ``gene``,
        ``similarity`` (cosine to the signature), ``rank`` (1 = most similar),
        ``percentile`` (fraction of knockouts at least as similar), and the map
        coordinates ``x`` and ``y``.  With ``layout="pca"`` the projected
        coordinates of the signature are stored in ``out.attrs
        ["signature_projection"]`` (length-2 array).

    Notes
    -----
    The numerical semantics follow scTenifoldKnk 2.0.0's R
    ``perturbationMap()`` exactly: the distance ranking is over all genes of the
    network (not only the shared ones), the knocked-out gene is zeroed before the
    shared-gene subset is taken, and the rank/percentile tie methods match R.

    Deliberate deviations from the R function:

    * ``directions`` are aligned by label (rows = knockouts, columns = genes) and
      ``NaN`` directions are treated as ``0`` (undetermined).  R does not
      re-align and would propagate ``NA``.
    * A signature with zero norm over the shared genes raises :class:`ValueError`
      instead of returning ``NaN`` similarities.
    * ``layout`` must be spelled exactly (R's ``match.arg`` accepts prefixes).
    * Singular vectors are defined up to sign, so the ``y`` coordinates (and the
      PCA axes) may be flipped relative to R.
    * Labels are placed with a small fixed offset instead of R's
      collision-avoiding ``placeLabels()``; this changes the drawing only, never
      the returned table.
    """
    if layout not in _LAYOUTS:
        raise ValueError(
            f"layout must be one of {_LAYOUTS}, got {layout!r}"
        )
    if plot is False and save_path is not None:
        raise ValueError("save_path requires plot=True")
    if n_labels is None or int(n_labels) < 0:
        raise ValueError("n_labels must be a non-negative integer")
    n_labels = int(n_labels)

    D = _coerce_distances(distances)
    S = _coerce_directions(directions, D)
    sig = _coerce_signature(signature)

    P = _signed_profiles(D, S)

    shared = _shared_genes(D, sig)
    if len(shared) < _MIN_SHARED_GENES:
        raise ValueError(
            "signature shares fewer than 10 genes with the network "
            f"(shared: {len(shared)})"
        )

    # Distances were ranked over all columns; subset to the shared genes now.
    column_index = {}
    for j, gene in enumerate(D.columns):
        column_index.setdefault(gene, j)
    P = P[:, [column_index[g] for g in shared]]
    s = sig.reindex(shared).to_numpy(dtype=float)

    nP = np.sqrt(np.sum(P ** 2, axis=1))
    keep = nP > 0
    kept_genes = [gene for gene, k in zip(D.index, keep) if k]
    P = P[keep]
    nP = nP[keep]
    if P.shape[0] < _MIN_KNOCKOUTS:
        raise ValueError(
            "at least 3 knockouts with a non-zero profile are needed "
            f"(found {P.shape[0]})"
        )

    s_norm = float(np.sqrt(np.sum(s ** 2)))
    if s_norm == 0:
        raise ValueError(
            "signature has zero norm over the shared genes; the cosine "
            "similarity is undefined"
        )
    similarity = (P @ s) / (nP * s_norm)

    signature_projection: Optional[np.ndarray] = None
    if layout == "signature":
        x = similarity
        y = _similarity_layout(P, nP, s)
    else:
        xy, signature_projection = _pca_layout(P, s)
        x = xy[:, 0]
        y = xy[:, 1]

    n = len(kept_genes)
    negative = -similarity
    out = pd.DataFrame(
        {
            "gene": kept_genes,
            "similarity": similarity,
            "rank": pd.Series(negative).rank(method="min").to_numpy(),
            "percentile": pd.Series(negative).rank(method="max").to_numpy() / n,
            "x": x,
            "y": y,
        },
        columns=OUTPUT_COLUMNS,
    )
    out = out.sort_values(
        "similarity", ascending=False, kind="stable"
    ).reset_index(drop=True)
    out.attrs = {"signature_projection": signature_projection}

    highlight = _validate_genes_argument(genes)
    gene_set = set(kept_genes)
    missing_genes = [g for g in highlight if g not in gene_set]
    if missing_genes:
        warnings.warn(
            "The following genes are not among the perturbed genes with a "
            "non-zero profile: " + ", ".join(missing_genes),
            UserWarning,
            stacklevel=2,
        )

    if plot:
        _plot_map(
            out,
            layout=layout,
            highlighted=highlight,
            n_labels=n_labels,
            ax=ax,
            save_path=save_path,
            signature_projection=signature_projection,
        )

    return out


# ─── Transcriptome-wide result container ────────────────────────────────────


@dataclass
class TranscriptomeWideResult:
    """Container for a transcriptome-wide virtual-knockout run.

    Mirrors the two slots returned by R's
    ``scTenifoldKnk(transcriptomeWide = TRUE)`` plus the WT network::

        res = TranscriptomeWideResult(
            wt_network=wt,                # genes x genes, optional
            distances=perturbation_distances,   # knockouts x genes
            directions=perturbation_directions, # same shape, optional
        )
        res.perturbation_map(signature)            # -> DataFrame
        res.signed_profile("Gata1")                # -> Series

    Attributes
    ----------
    wt_network : pandas.DataFrame, optional
        The wild-type network (genes x genes) the knockouts were simulated on.
    distances : pandas.DataFrame
        Perturbation distances, knockouts as rows (``perturbationDistances``).
    directions : pandas.DataFrame, optional
        Predicted directions, same shape as ``distances``
        (``perturbationDirections``).  ``None`` when ``dr_direction=False``.
    ko_genes : list of str
        Knocked-out genes; defaults to ``distances.index``.
    metadata : dict
        Free-form metadata (parameters, timings, ...).
    """

    wt_network: Optional[pd.DataFrame] = None
    distances: Optional[pd.DataFrame] = None
    directions: Optional[pd.DataFrame] = None
    ko_genes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("wt_network", "distances", "directions"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, pd.DataFrame):
                raise TypeError(
                    f"{name} must be a pandas DataFrame or None, "
                    f"got {type(value).__name__}"
                )
        if self.distances is not None:
            self.distances = _coerce_distances(self.distances)
            if not self.ko_genes:
                self.ko_genes = list(self.distances.index)
        self.ko_genes = [str(g) for g in self.ko_genes]

    # -- convenient read-only views -----------------------------------------
    @property
    def genes(self) -> List[str]:
        """Gene columns of the perturbation matrices."""
        return [] if self.distances is None else list(self.distances.columns)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def n_knockouts(self) -> int:
        return 0 if self.distances is None else int(self.distances.shape[0])

    # -- derived quantities --------------------------------------------------
    def signed_profile(
        self,
        gene: str,
        genes: Optional[Sequence[str]] = None,
    ) -> pd.Series:
        """Signed perturbation profile of one knockout (like R's ``profileOf``).

        ``rank(distances[gene, ]) / n_genes * directions[gene, ]`` with the
        knocked-out gene itself set to zero.  Restrict to ``genes`` when a
        subset is requested.
        """
        D = _coerce_distances(self.distances)
        S = _coerce_directions(self.directions, D)
        row_positions = {g: i for i, g in enumerate(D.index)}
        if gene not in row_positions:
            raise KeyError(f"unknown knockout gene: {gene!r}")
        P = _signed_profiles(D, S)
        row = pd.Series(P[row_positions[gene]], index=D.columns)
        if genes is not None:
            if isinstance(genes, str):
                genes = [genes]
            row = row.reindex(list(genes))
        return row

    def profile(
        self,
        gene: str,
        genes: Optional[Sequence[str]] = None,
    ) -> pd.Series:
        """Alias for :meth:`signed_profile`."""
        return self.signed_profile(gene, genes=genes)

    def perturbation_map(
        self, signature: Union[pd.Series, Mapping[str, float]], **kwargs: Any
    ) -> pd.DataFrame:
        """Run :func:`perturbation_map` on this result's matrices."""
        return perturbation_map(
            self.distances, self.directions, signature, **kwargs
        )

    # -- construction --------------------------------------------------------
    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "TranscriptomeWideResult":
        """Build a result from a dict using Python or R output names.

        Accepts ``distances``/``perturbationDistances``,
        ``directions``/``perturbationDirections``,
        ``wt_network``/``tensorNetworks`` (with a ``WT`` entry), ``ko_genes``
        and ``metadata``.
        """
        if not isinstance(data, MappingABC):
            raise TypeError(
                "data must be a mapping of the transcriptome-wide output"
            )
        distances = data.get("distances", data.get("perturbationDistances"))
        directions = data.get("directions", data.get("perturbationDirections"))
        wt_network = data.get("wt_network")
        if wt_network is None:
            tensor_networks = data.get("tensorNetworks")
            if isinstance(tensor_networks, MappingABC):
                wt_network = tensor_networks.get("WT")
        ko_genes = data.get("ko_genes")
        if ko_genes is None and distances is not None:
            ko_genes = list(distances.index)
        combined_metadata: Dict[str, Any] = dict(data.get("metadata") or {})
        if metadata:
            combined_metadata.update(metadata)
        return cls(
            wt_network=wt_network,
            distances=distances,
            directions=directions,
            ko_genes=list(ko_genes) if ko_genes is not None else [],
            metadata=combined_metadata,
        )
