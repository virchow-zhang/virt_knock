"""Tests for :mod:`virt_knock.perturbation` — port of scTenifoldKnk 2.0.0
``R/perturbationMap.R``.

The numerical expectations were taken from the R reference implementation and
its testthat suite (``tests/testthat/test-perturbationMap.R``); a parity test
runs the original R function with Rscript when it is available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# The package imports torch; set this before importing it (see core.py).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from virt_knock.perturbation import (
    OUTPUT_COLUMNS,
    TranscriptomeWideResult,
    perturbation_map,
)

# ─── Synthetic data ─────────────────────────────────────────────────────────

GENES = [f"g{i}" for i in range(1, 61)]
KNOCKOUTS = GENES[:20]


def make_data(seed: int = 0):
    """20 knockouts x 60 genes of synthetic distances and +/-1 directions."""
    rng = np.random.default_rng(seed)
    distances = pd.DataFrame(
        rng.gamma(2.0, 1.0, size=(len(KNOCKOUTS), len(GENES))),
        index=KNOCKOUTS,
        columns=GENES,
    )
    directions = pd.DataFrame(
        rng.choice([-1.0, 1.0], size=distances.shape),
        index=KNOCKOUTS,
        columns=GENES,
    )
    return distances, directions


def profile_of(distances: pd.DataFrame, directions: pd.DataFrame, gene: str) -> pd.Series:
    """Independent reference implementation of the signed profile formula."""
    p = (
        rankdata(distances.loc[gene].to_numpy(dtype=float), method="average")
        / distances.shape[1]
        * directions.loc[gene].to_numpy(dtype=float)
    )
    p[list(distances.columns).index(gene)] = 0.0
    return pd.Series(p, index=distances.columns, name=gene)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture()
def data():
    return make_data()


@pytest.fixture()
def signature(data):
    distances, directions = data
    rng = np.random.default_rng(2)
    return profile_of(distances, directions, "g7") + pd.Series(
        rng.normal(0.0, 0.05, size=len(GENES)), index=GENES
    )


# ─── Basic map / ranking ────────────────────────────────────────────────────


def test_knockout_that_generated_signature_ranks_first(data, signature):
    distances, directions = data
    M = perturbation_map(distances, directions, signature, genes="g7", plot=False)

    assert M["gene"].iloc[0] == "g7"
    assert M["rank"].iloc[0] == 1
    assert (np.diff(M["similarity"].to_numpy()) <= 0).all()
    assert (M["similarity"].to_numpy() >= -1 - 1e-12).all()
    assert (M["similarity"].to_numpy() <= 1 + 1e-12).all()
    # "signature" layout: x is the similarity
    np.testing.assert_array_equal(M["x"].to_numpy(), M["similarity"].to_numpy())
    assert list(M.columns) == OUTPUT_COLUMNS
    assert list(M.index) == list(range(len(KNOCKOUTS)))
    # rank/percentile follow R's rank(-similarity, ties = "min"/"max")
    assert M["rank"].iloc[-1] == len(KNOCKOUTS)
    assert M["percentile"].iloc[0] == pytest.approx(1.0 / len(KNOCKOUTS))
    assert M["percentile"].iloc[-1] == pytest.approx(1.0)
    assert (np.diff(M["rank"].to_numpy()) >= 0).all()


def test_similarity_is_cosine_of_signed_profile(data, signature):
    distances, directions = data
    M = perturbation_map(distances, directions, signature, plot=False)

    p = profile_of(distances, directions, "g20")
    expected = float(
        np.sum(p.to_numpy() * signature.to_numpy())
        / np.sqrt(
            np.sum(p.to_numpy() ** 2) * np.sum(signature.to_numpy() ** 2)
        )
    )
    got = M.loc[M["gene"] == "g20", "similarity"].item()
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_reversed_signature_negates_every_similarity(data, signature):
    distances, directions = data
    M = perturbation_map(distances, directions, signature, plot=False)
    R = perturbation_map(distances, directions, -signature, plot=False)

    ordered = R.set_index("gene")["similarity"].reindex(M["gene"]).to_numpy()
    np.testing.assert_array_equal(ordered, -M["similarity"].to_numpy())


def test_na_distances_are_filled_with_zero(data, signature):
    distances, directions = data
    distances = distances.copy()
    distances.iloc[2, 5] = np.nan
    filled = distances.fillna(0.0)

    M = perturbation_map(distances, directions, signature, plot=False)
    F = perturbation_map(filled, directions, signature, plot=False)
    np.testing.assert_array_equal(M["similarity"], F["similarity"])
    np.testing.assert_array_equal(M["gene"], F["gene"])


def test_knockouts_with_zero_profile_are_dropped(data, signature):
    distances, directions = data
    directions = directions.copy()
    directions.loc["g1"] = 0.0

    M = perturbation_map(distances, directions, signature, plot=False)
    assert "g1" not in set(M["gene"])
    assert len(M) == len(KNOCKOUTS) - 1

    too_few = directions.iloc[:3].copy()
    too_few.iloc[1:] = 0.0
    with pytest.raises(ValueError, match="at least 3 knockouts"):
        perturbation_map(distances.iloc[:3], too_few, signature, plot=False)


# ─── PCA layout ─────────────────────────────────────────────────────────────


def test_pca_layout_projects_signature(data):
    distances, directions = data
    sig = profile_of(distances, directions, "g7")

    M = perturbation_map(
        distances, directions, sig, layout="pca", plot=False
    )
    projection = M.attrs["signature_projection"]
    assert len(projection) == 2
    assert np.all(np.isfinite(projection))
    assert np.all(np.isfinite(M["x"])) and np.all(np.isfinite(M["y"]))
    # x/y are PCA coordinates, not the cosine similarity
    assert not np.allclose(M["x"].to_numpy(), M["similarity"].to_numpy())
    # The projection is scaled to the 99th percentile of the knockout radii.
    radius = np.sqrt(M["x"].to_numpy() ** 2 + M["y"].to_numpy() ** 2)
    assert np.linalg.norm(projection) == pytest.approx(
        np.percentile(radius, 99.0), rel=1e-12, abs=1e-12
    )


# ─── Plotting ───────────────────────────────────────────────────────────────


def test_plot_smoke(data, signature, tmp_path):
    distances, directions = data

    # plot=False draws nothing.
    before = set(plt.get_fignums())
    perturbation_map(distances, directions, signature, plot=False)
    assert set(plt.get_fignums()) == before

    # plot=True on a new figure.
    perturbation_map(
        distances, directions, signature, genes=["g7"], n_labels=5, plot=True
    )
    fig = plt.gcf()
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert len(ax.collections) >= 2  # points + highlighted-gene ring
    assert ax.get_title() == "Perturbation map"
    assert "Similarity" in ax.get_xlabel()
    assert ax.get_legend() is not None

    # Existing axes can be reused.
    fig2, ax2 = plt.subplots()
    perturbation_map(distances, directions, signature, plot=True, ax=ax2)
    assert len(ax2.collections) >= 1

    # save_path writes a PNG.
    png = tmp_path / "map.png"
    perturbation_map(
        distances, directions, signature, genes=["g7"], save_path=png
    )
    assert png.is_file() and png.stat().st_size > 0


def test_plot_pca_layout_smoke(data):
    distances, directions = data
    sig = profile_of(distances, directions, "g7")
    perturbation_map(
        distances, directions, sig, genes=["g7", "g8"], layout="pca", plot=True
    )
    fig = plt.gcf()
    assert len(fig.axes) == 1
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "signature" in labels
    assert fig.axes[0].get_xlabel() == "PC1"
    assert fig.axes[0].get_ylabel() == "PC2"


def test_save_path_requires_plot(data, signature, tmp_path):
    distances, directions = data
    with pytest.raises(ValueError, match="save_path requires plot"):
        perturbation_map(
            distances, directions, signature, plot=False,
            save_path=tmp_path / "x.png",
        )


# ─── Invalid inputs ─────────────────────────────────────────────────────────


def test_missing_directions(data, signature):
    distances, _ = data
    with pytest.raises(ValueError, match="direction"):
        perturbation_map(distances, None, signature, plot=False)


def test_missing_distances(signature):
    with pytest.raises(ValueError, match="distances must be provided"):
        perturbation_map(None, None, signature, plot=False)


def test_unnamed_signature(data, signature):
    distances, directions = data
    with pytest.raises(ValueError, match="named numeric"):
        perturbation_map(
            distances, directions, pd.Series(signature.to_numpy()), plot=False
        )
    with pytest.raises(ValueError, match="named numeric"):
        perturbation_map(distances, directions, np.asarray(signature), plot=False)


def test_signature_with_too_few_shared_genes(data):
    distances, directions = data
    with pytest.raises(ValueError, match="fewer than 10"):
        perturbation_map(
            distances, directions, pd.Series({"x": 1.0, "y": 2.0}), plot=False
        )


def test_unknown_highlight_gene_warns(data, signature):
    distances, directions = data
    with pytest.warns(UserWarning, match="notAGene"):
        perturbation_map(
            distances, directions, signature, genes="notAGene", plot=False
        )


def test_invalid_layout_and_n_labels(data, signature):
    distances, directions = data
    with pytest.raises(ValueError, match="layout"):
        perturbation_map(distances, directions, signature, layout="mds", plot=False)
    with pytest.raises(ValueError, match="n_labels"):
        perturbation_map(distances, directions, signature, n_labels=-1, plot=False)


def test_unaligned_directions_are_rejected(data, signature):
    distances, directions = data
    subset = directions.iloc[:-1]
    with pytest.raises(ValueError, match="missing"):
        perturbation_map(distances, subset, signature, plot=False)


def test_directions_are_realigned_by_label(data, signature):
    distances, directions = data
    shuffled = directions.iloc[::-1]
    M = perturbation_map(distances, directions, signature, plot=False)
    S = perturbation_map(distances, shuffled, signature, plot=False)
    np.testing.assert_array_equal(M["similarity"], S["similarity"])


# ─── TranscriptomeWideResult container ─────────────────────────────────────


def test_transcriptome_wide_result(data, signature):
    distances, directions = data
    res = TranscriptomeWideResult(distances=distances, directions=directions)

    assert res.ko_genes == KNOCKOUTS
    assert res.genes == GENES
    assert res.n_genes == len(GENES)
    assert res.n_knockouts == len(KNOCKOUTS)

    prof = res.signed_profile("g7")
    pd.testing.assert_series_equal(
        prof, profile_of(distances, directions, "g7"), check_names=False
    )
    assert prof["g7"] == 0.0
    pd.testing.assert_series_equal(prof, res.profile("g7"), check_names=False)

    M = res.perturbation_map(signature, plot=False)
    N = perturbation_map(distances, directions, signature, plot=False)
    pd.testing.assert_frame_equal(M, N)

    # R-style dict keys, including the WT network.
    wt = pd.DataFrame(np.eye(len(GENES)), index=GENES, columns=GENES)
    res2 = TranscriptomeWideResult.from_dict(
        {
            "perturbationDistances": distances,
            "perturbationDirections": directions,
            "tensorNetworks": {"WT": wt},
            "metadata": {"ma_method": "heat"},
        }
    )
    assert res2.wt_network is wt
    assert res2.metadata["ma_method"] == "heat"
    assert res2.distances is distances
    assert res2.ko_genes == KNOCKOUTS


def test_transcriptome_wide_result_without_directions(data, signature):
    distances, _ = data
    res = TranscriptomeWideResult(distances=distances)
    with pytest.raises(ValueError, match="direction"):
        res.perturbation_map(signature, plot=False)
    with pytest.raises(ValueError, match="direction"):
        res.signed_profile("g7")


# ─── R parity ──────────────────────────────────────────────────────────────

_R_DIR = Path(
    os.environ.get(
        "SCTENIFOLDKNK_R_DIR", Path(__file__).resolve().parents[2] / "_recon/scTenifoldKnk"
    )
)
_R_SCRIPT = _R_DIR / "R" / "perturbationMap.R"
_RSCRIPT = os.environ.get("RSCRIPT") or shutil.which("Rscript")
if not _RSCRIPT:
    _candidate = Path(r"C:\Program Files\R\R-4.6.0\bin\Rscript.exe")
    if _candidate.exists():
        _RSCRIPT = str(_candidate)
_R_AVAILABLE = bool(_RSCRIPT) and _R_SCRIPT.is_file()

_R_DRIVER = """
args <- commandArgs(trailingOnly = TRUE)
refDir <- args[1]
dataDir <- args[2]
source(file.path(refDir, "R", "perturbationMap.R"), local = FALSE)
D <- as.matrix(read.csv(file.path(dataDir, "distances.csv"),
                        row.names = 1, check.names = FALSE))
S <- as.matrix(read.csv(file.path(dataDir, "directions.csv"),
                        row.names = 1, check.names = FALSE))
sigDf <- read.csv(file.path(dataDir, "signature.csv"), check.names = FALSE)
sig <- setNames(sigDf$value, sigDf$gene)
M <- perturbationMap(
  list(perturbationDistances = D, perturbationDirections = S),
  signature = sig, plot = FALSE
)
out <- data.frame(gene = as.character(M$gene), similarity = M$similarity,
                  rank = M$rank, percentile = M$percentile,
                  x = M$x, y = M$y)
write.csv(out, file.path(dataDir, "r_out.csv"), row.names = FALSE)
"""


@pytest.mark.skipif(
    not _R_AVAILABLE,
    reason="Rscript or scTenifoldKnk R sources not available",
)
def test_parity_with_r_reference(tmp_path):
    """Compare similarity/rank/percentile/x/y with the original R function."""
    # Synthetic data with ties in the distances and undetermined directions, to
    # exercise R's average-tie ranking and direction zeros.
    rng = np.random.default_rng(11)
    distances = pd.DataFrame(
        rng.gamma(2.0, 1.0, size=(len(KNOCKOUTS), len(GENES))),
        index=KNOCKOUTS,
        columns=GENES,
    )
    distances.iloc[0, 0:3] = distances.iloc[0, 3]  # ties
    distances.iloc[5, :] = distances.iloc[5, 0]  # all-distances tie
    directions = pd.DataFrame(
        rng.choice([-1.0, 0.0, 1.0], size=distances.shape, p=[0.4, 0.2, 0.4]),
        index=KNOCKOUTS,
        columns=GENES,
    )
    signature = profile_of(distances, directions, "g5") + pd.Series(
        rng.normal(0.0, 0.05, size=len(GENES)), index=GENES
    )

    distances.to_csv(
        tmp_path / "distances.csv", float_format="%.17g"
    )
    directions.to_csv(
        tmp_path / "directions.csv", float_format="%.17g"
    )
    pd.DataFrame({"gene": signature.index, "value": signature.to_numpy()}).to_csv(
        tmp_path / "signature.csv", index=False, float_format="%.17g"
    )
    driver = tmp_path / "run_parity.R"
    driver.write_text(_R_DRIVER, encoding="utf-8")

    result = subprocess.run(
        [str(_RSCRIPT), "--vanilla", str(driver), str(_R_DIR), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Rscript failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    r_out = pd.read_csv(tmp_path / "r_out.csv")

    M = perturbation_map(distances, directions, signature, plot=False)
    assert list(M["gene"]) == list(r_out["gene"])
    np.testing.assert_allclose(
        M["similarity"].to_numpy(), r_out["similarity"].to_numpy(),
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_array_equal(
        M["rank"].to_numpy(), r_out["rank"].to_numpy()
    )
    np.testing.assert_allclose(
        M["percentile"].to_numpy(), r_out["percentile"].to_numpy(),
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        M["x"].to_numpy(), r_out["x"].to_numpy(), rtol=1e-12, atol=1e-12
    )
    # Singular vectors are defined up to sign: y may be flipped relative to R.
    y_py = M["y"].to_numpy()
    y_r = r_out["y"].to_numpy()
    assert np.allclose(y_py, y_r, rtol=1e-10, atol=1e-10) or np.allclose(
        y_py, -y_r, rtol=1e-10, atol=1e-10
    )
