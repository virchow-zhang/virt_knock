"""Tests for the core pipeline (scTenifoldKnk 2.0 workflow).

Covers the pieces added in v0.4: CPM normalization, R-compatible Box-Cox /
chi-square statistics with the floating-point noise rule, the empirical null,
predicted direction columns, heat manifold alignment and transcriptome-wide
perturbation.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from virt_knock.core import (
    _boxcox_transform,
    cal_fdr,
    cpm_normalize,
    differential_regulation,
    differential_regulation_from_distances,
    scTenifoldKnkCUDA,
)


# ─── helpers ────────────────────────────────────────────────────────────────

def simulate_modules(n_genes=30, n_cells=300, seed=1):
    """Counts with three gene modules (same generator as the R test suite)."""
    rng = np.random.default_rng(seed)
    modules = rng.gamma(shape=2.0, scale=1.0, size=(3, n_cells))
    loadings = np.zeros((n_genes, 3))
    idx = np.arange(n_genes)
    loadings[idx, idx % 3] = rng.uniform(0.5, 2.0, size=n_genes)
    lam = 5.0 * loadings @ modules
    counts = rng.poisson(lam)
    genes = [f"g{i + 1}" for i in range(n_genes)]
    cells = [f"c{i + 1}" for i in range(n_cells)]
    return pd.DataFrame(counts, index=genes, columns=cells)


QC_KWS = dict(
    min_lib_size=30,
    remove_outlier_cells=False,
    min_percent=0.05,
    min_exp_avg=0.0,
    min_exp_sum=0.0,
)


# ─── FDR / CPM ─────────────────────────────────────────────────────────────

def test_cal_fdr_matches_benjamini_hochberg():
    multipletests = pytest.importorskip(
        "statsmodels.stats.multitest").multipletests
    p = np.array([0.001, 0.02, 0.03, 0.2, 0.5])
    expected = multipletests(p, method="fdr_bh")[1]
    np.testing.assert_allclose(cal_fdr(p), expected, rtol=1e-10)


def test_cpm_normalize_makes_every_cell_one_million():
    df = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]],
                      index=["a", "b"], columns=["c1", "c2", "c3"])
    out = cpm_normalize(df)
    np.testing.assert_allclose(out.sum(axis=0).to_numpy(), 1e6, rtol=1e-10)
    np.testing.assert_allclose(out.iloc[0, 0], 1.0 / 4.0 * 1e6, rtol=1e-12)


def test_cpm_normalize_warns_on_zero_library_size_cell():
    df = pd.DataFrame([[0.0, 1.0], [0.0, 1.0]], index=["a", "b"],
                      columns=["c1", "c2"])
    with pytest.warns(UserWarning, match="zero library size"):
        out = cpm_normalize(df)
    assert np.isnan(out.loc["a", "c1"])


# ─── Box-Cox / statistics ──────────────────────────────────────────────────

def test_boxcox_transform_is_finite_and_rank_preserving():
    d = np.array([0.0, 0.02, 0.1, 0.4, 1.0, 2.5])
    nD = _boxcox_transform(d)
    assert nD.shape == d.shape
    assert np.all(np.isfinite(nD))
    order = np.argsort(d)
    assert np.all(np.diff(nD[order]) >= -1e-12)


def test_ko_genes_are_excluded_from_the_expectation():
    genes = [f"g{i}" for i in range(5)]
    d = np.array([3.0, 1.0, 1.0, 2.0, 0.5])
    res = differential_regulation_from_distances(
        d, genes, ko_genes=["g0"], noise_level=0.0)
    expected_e = np.mean(d[1:] ** 2)
    row = res.set_index("Gene").loc["g0"]
    assert row["FC"] == pytest.approx(3.0 ** 2 / expected_e)
    # Every gene is reported, including the knocked-out one
    assert set(res["Gene"]) == set(genes)
    assert list(res["p-value"]) == sorted(res["p-value"])


def test_noise_level_sets_p_values_to_one():
    genes = [f"g{i}" for i in range(4)]
    d = np.array([0.0, 0.0, 1.0, 2.0])
    res = differential_regulation_from_distances(
        d, genes, ko_genes=["g2"], noise_level=1e-12).set_index("Gene")
    assert res.loc["g0", "p-value"] == 1.0
    assert res.loc["g1", "p-value"] == 1.0
    assert res.loc["g3", "p-value"] < 1.0


def test_all_noise_warns_and_sets_all_p_values_to_one():
    genes = ["a", "b", "c"]
    with pytest.warns(UserWarning, match="numerical noise"):
        res = differential_regulation_from_distances(
            np.zeros(3), genes, ko_genes=["a"], noise_level=1e-12)
    assert np.all(res["p-value"].to_numpy() == 1.0)


def test_all_knocked_out_raises():
    with pytest.raises(ValueError, match="not knocked out"):
        differential_regulation_from_distances(
            np.array([1.0, 2.0]), ["a", "b"], ko_genes=["a", "b"])


def test_direction_columns_follow_the_sign_of_the_score():
    genes = ["a", "b", "c", "d"]
    d = np.array([5.0, 1.0, 2.0, 3.0])
    res = differential_regulation_from_distances(
        d, genes, ko_genes=["a"], noise_level=0.0,
        direction=np.array([0.5, -0.2, 0.0, 0.1]),
    ).set_index("Gene")
    assert res.loc["a", "direction"] == "down"
    assert np.isnan(res.loc["a", "directionScore"])
    assert res.loc["b", "direction"] == "down"
    assert res.loc["c", "direction"] is None or pd.isna(res.loc["c", "direction"])
    assert res.loc["d", "direction"] == "up"


def test_empirical_null_gives_finite_p_values():
    rng = np.random.default_rng(0)
    d = np.abs(rng.normal(0.2, 0.1, size=200))
    d[0] = 5.0
    genes = [f"g{i}" for i in range(d.size)]
    res = differential_regulation_from_distances(
        d, gene_names=genes, ko_genes=["g0"], noise_level=0.0,
        empirical_null=True)
    assert np.all(np.isfinite(res["p-value"]))


def test_differential_regulation_from_manifold_alignment():
    genes = ["g0", "g1", "g2", "g3"]
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Y = np.array([[1.0, 0.0], [1.5, 0.0], [0.0, 1.2], [1.0, 1.1]])
    ma = pd.DataFrame(
        np.vstack([X, Y]),
        index=[f"X_{g}" for g in genes] + [f"Y_{g}" for g in genes],
        columns=["NLMA_1", "NLMA_2"],
    )
    res = differential_regulation(ma, ko_genes=["g0"])
    expected = np.linalg.norm(X - Y, axis=1)
    np.testing.assert_allclose(
        res.set_index("Gene").loc[genes, "Distance"], expected)
    assert len(res) == 4


# ─── pipeline ──────────────────────────────────────────────────────────────

def test_single_knockout_manifold_mode_reports_direction():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, "g1", n_nets=2, n_samp_cells=200, q=0.9, cpm=False,
        ma_method="manifold", random_state=0, qc_kws=QC_KWS,
    )
    res = sc.run()
    assert {"Gene", "Distance", "Z", "FC", "p-value", "adjusted_p-value",
            "direction", "directionScore"} <= set(res.columns)
    row = res.set_index("Gene").loc["g1"]
    assert row["direction"] == "down"
    assert np.isnan(row["directionScore"])
    assert np.all(np.diag(sc.wt_tensor.to_numpy()) == 0)


def test_single_knockout_heat_mode_ranks_ko_gene_first():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, "g1", n_nets=2, n_samp_cells=200, q=0.9, cpm=False,
        ma_method="heat", random_state=0, qc_kws=QC_KWS,
    )
    res = sc.run()
    assert res.iloc[0]["Gene"] == "g1"


def test_transcriptome_wide_heat_mode_shapes_and_directions():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, None, n_nets=2, n_samp_cells=200, q=0.9, cpm=False,
        transcriptome_wide=True, random_state=0, qc_kws=QC_KWS,
    )
    result = sc.run_transcriptome_wide(target_genes=["g1", "g4", "g7"])
    n_genes = len(sc.wt_tensor)
    assert result.distances.shape == (3, n_genes)
    assert list(result.distances.index) == ["g1", "g4", "g7"]
    assert list(result.distances.columns) == list(sc.wt_tensor.index)
    assert (result.distances.to_numpy() >= 0).all()
    assert result.directions is not None
    assert result.directions.shape == (3, n_genes)
    assert set(np.unique(result.directions.to_numpy())) <= {-1.0, 0.0, 1.0}


def test_run_dispatches_to_transcriptome_wide():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, ["g1", "g4"], n_nets=2, n_samp_cells=200, q=0.9, cpm=False,
        transcriptome_wide=True, random_state=0, qc_kws=QC_KWS,
    )
    result = sc.run()
    assert result.distances.shape[0] == 2


def test_unknown_target_gene_raises():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, None, n_nets=2, n_samp_cells=200, q=0.9, cpm=False,
        transcriptome_wide=True, random_state=0, qc_kws=QC_KWS,
    )
    with pytest.raises(ValueError, match="not present in the WT network"):
        sc.run_transcriptome_wide(target_genes=["notAGene"])


# ─── scTenifoldKnk 2.0 parity details ───────────────────────────────────────

def test_differential_regulation_ko_genes_validation():
    genes = [f"g{i}" for i in range(4)]
    d = np.array([5.0, 0.5, 0.2, 0.1])
    # R excludes no gene when gKO is NULL
    default = differential_regulation_from_distances(d, gene_names=genes)
    no_ko = differential_regulation_from_distances(
        d, gene_names=genes, ko_genes=[])
    np.testing.assert_allclose(default["FC"], no_ko["FC"])
    expected_e = np.mean(d ** 2)
    np.testing.assert_allclose(no_ko["FC"].to_numpy(), d ** 2 / expected_e)
    # a string is one gene (R accepts a character vector), duplicates removed
    single = differential_regulation_from_distances(
        d, gene_names=genes, ko_genes="g0")
    dup = differential_regulation_from_distances(
        d, gene_names=genes, ko_genes=["g0", "g0"])
    np.testing.assert_allclose(single["FC"], dup["FC"])
    # unknown genes raise, as R dRegulation does
    with pytest.raises(ValueError, match="not present"):
        differential_regulation_from_distances(
            d, gene_names=genes, ko_genes=["notAGene"])


def test_duplicate_ko_genes_are_uniqued_in_the_pipeline():
    data = simulate_modules()
    sc = scTenifoldKnkCUDA(
        data, ["g1", "g1"], n_nets=2, n_samp_cells=150, q=0.9, cpm=False,
        random_state=0, qc_kws=QC_KWS,
    )
    assert sc.ko_genes == ["g1"]
    sc.prepare()
    assert sc.wt_tensor is not None


def test_constant_distances_follow_the_r_degenerate_path():
    from virt_knock.core import _boxcox_transform
    d = np.full(5, 0.5)
    np.testing.assert_allclose(_boxcox_transform(d), d ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = differential_regulation_from_distances(
            d, gene_names=[f"g{i}" for i in range(5)], ko_genes=["g0"],
            noise_level=0.0)
    assert np.isnan(res["Z"]).all()


def test_qc_filters_cells_by_mitochondrial_fraction():
    from virt_knock.core import run_qc
    counts = pd.DataFrame(
        [[1, 1, 1, 90], [5, 5, 5, 5], [5, 5, 5, 5]],
        index=["mt-Co1", "g2", "g3"],
        columns=["c1", "c2", "c3", "c4"],
    )
    out = run_qc(
        counts, min_lib_size=0, remove_outlier_cells=False, max_mt_ratio=0.1,
        min_percent=0.0, min_exp_avg=0.0, min_exp_sum=0.0,
    )
    assert "c4" not in out.columns
    assert list(out.columns) == ["c1", "c2", "c3"]


def test_pipeline_exact_pc_and_cp_tensor():
    data = simulate_modules(n_genes=24, n_cells=150)
    sc = scTenifoldKnkCUDA(
        data, "g1", n_nets=2, n_samp_cells=100, q=0.9, cpm=True,
        pc_method="exact", td_method="cp", td_k=2, td_max_iter=200,
        ma_method="heat", random_state=0, qc_kws=QC_KWS,
    )
    res = sc.run()
    assert len(res) > 0
    assert np.isfinite(sc.wt_tensor.to_numpy()).all()
    # CP reconstruction is rounded to td_n_decimal
    vals = sc.wt_tensor.to_numpy().ravel()
    np.testing.assert_allclose(vals, np.round(vals, 3), atol=1e-9)


def test_version_and_public_exports():
    import virt_knock
    assert virt_knock.__version__ == "0.6.2+audit.2"
    for name in ("pc_network_exact", "tensor_decompose_cp", "heat_kernel",
                 "perturbation_map", "scTenifoldKnkCUDA"):
        assert hasattr(virt_knock, name)
