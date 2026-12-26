"""Regression tests for v0.6.3 audit fixes and edge cases."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix

from virt_knock import _r_numerics, core, enrichment, heat, pcnet, prior

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_df(n_genes: int = 20, n_cells: int = 80, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(6.0, size=(n_genes, n_cells))
    return pd.DataFrame(
        counts,
        index=[f"g{i}" for i in range(n_genes)],
        columns=[f"c{i}" for i in range(n_cells)],
    )


def test_no_global_runtime_warning_filter():
    """Importing virt_knock must not install a process-wide ignore filter on RuntimeWarning."""
    for action, _msg, category, module, lineno in warnings.filters:
        if action == "ignore" and category is RuntimeWarning and not module and lineno == 0:
            pytest.fail("virt_knock installed a global RuntimeWarning ignore filter")


@pytest.mark.parametrize("use_device_path", [False, True])
def test_heat_gpu_and_cpu_paths_validate_t_and_finiteness(monkeypatch, use_device_path):
    counts = _synthetic_df(10, 30)
    wt_arr = np.full((10, 10), 0.2, dtype=np.float64)
    np.fill_diagonal(wt_arr, 0.0)
    wt = pd.DataFrame(wt_arr, index=counts.index, columns=counts.index)

    monkeypatch.setattr(
        heat,
        "_correlation_device",
        (lambda: torch.device("cpu")) if use_device_path else (lambda: None),
    )

    for bad_t in (-1.0, float("nan"), True, "5"):
        with pytest.raises(ValueError, match="non-negative"):
            heat.hk_manifold_alignment(wt, counts, gKO=["g0"], t=bad_t)
        with pytest.raises(ValueError, match="non-negative"):
            heat.knockout_direction(counts, gKO="g0", t=bad_t)

    bad_wt = wt.copy()
    bad_wt.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        heat.hk_manifold_alignment(bad_wt, counts, gKO=["g0"], t=5.0)

    # Precomputed tensor H with mismatched shape raises ValueError on both paths
    with pytest.raises(ValueError, match="different number of genes"):
        heat.hk_manifold_alignment(wt, counts, gKO=["g0"], H=torch.eye(4, dtype=torch.float64))


@pytest.mark.parametrize("use_device_path", [False, True])
def test_knockout_direction_zero_lib_size_raises_with_regress_lib_size(
    monkeypatch, use_device_path
):
    counts = _synthetic_df(10, 20)
    counts.iloc[:, 3] = 0  # zero-count cell

    monkeypatch.setattr(
        heat,
        "_correlation_device",
        (lambda: torch.device("cpu")) if use_device_path else (lambda: None),
    )
    with pytest.raises(ValueError, match="cannot regress library size"):
        heat.knockout_direction(counts, gKO="g0", regress_lib_size=True)


def test_randomized_pc_networks_accept_none_generator_and_preserve_torch_rng():
    df = _synthetic_df(18, 40)
    torch.manual_seed(12345)
    state_before = torch.random.get_rng_state().clone()

    nets_none = core.build_pc_networks(
        df, n_nets=2, n_samp_cells=25, method="randomized",
        random_state=None, verbose=False,
    )
    nets_gen = core.build_pc_networks(
        df, n_nets=2, n_samp_cells=25, method="randomized",
        random_state=np.random.default_rng(99), verbose=False,
    )
    nets_neg = core.build_pc_networks(
        df, n_nets=2, n_samp_cells=25, method="randomized",
        random_state=-42, rng_mode="r", verbose=False,
    )

    state_after = torch.random.get_rng_state()
    assert torch.equal(state_before, state_after)
    for group in (nets_none, nets_gen, nets_neg):
        assert len(group) == 2
        assert all(net.shape == (18, 18) and np.isfinite(net).all() for net in group)


def test_tensor_decompose_mean_supports_sparse_csr_matrices():
    rng = np.random.default_rng(11)
    dense = [
        rng.normal(size=(16, 16)) * (rng.random((16, 16)) < 0.25)
        for _ in range(3)
    ]
    sparse = [csr_matrix(m) for m in dense]
    names = np.array([f"g{i}" for i in range(16)])

    ref = core.tensor_decompose_mean(dense, names, verbose=False)
    got = core.tensor_decompose_mean(sparse, names, verbose=False)
    pd.testing.assert_frame_equal(ref, got, atol=1e-14)


def test_pc_network_exact_torch_packed_with_prior_matches_cpu():
    df = _synthetic_df(22, 45, seed=19)
    df.iloc[4, :] = 0  # constant gene
    names = list(df.index)
    prior_df = pd.DataFrame({
        "regulators": ["g0", "g2", "g2", "g4", "missing"],
        "targets": ["g5", "g7", "g7", "g1", "g3"],
    })

    cpu_dense = pcnet.pc_network_exact(
        df, n_comp=3, q=0.85, gene_names=names, device="cpu",
        prior_network=prior_df,
    )
    packed_csr = pcnet._pc_network_exact_torch(
        df.to_numpy(dtype=np.float64),
        names,
        3,
        0.85,
        True,
        False,
        prior_df,
        None,
        torch.device("cpu"),
        packed=True,
    )
    assert isinstance(packed_csr, csr_matrix)
    np.testing.assert_allclose(packed_csr.toarray(), cpu_dense, atol=1e-10)


def test_read_prior_network_preserves_gene_containing_target_substring(tmp_path):
    empty_file = tmp_path / "empty.tsv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        prior.read_prior_network(str(empty_file), sep="\t")

    no_header = tmp_path / "genes.tsv"
    no_header.write_text("TARGET1\tREGULATOR2\nGATA1\tFOXP3\n", encoding="utf-8")
    parsed = prior.read_prior_network(str(no_header), sep="\t")
    assert len(parsed) == 2
    assert parsed.iloc[0].tolist() == ["TARGET1", "REGULATOR2"]


def test_dense_alignment_and_r_numerics_validations(monkeypatch):
    a = pd.DataFrame(np.zeros((3, 3)), index=["g0", "g1", "g2"], columns=["g0", "g1", "g2"])
    with pytest.raises(RuntimeError, match="Insufficient nonzero eigenmodes"):
        core.manifold_alignment(a, a, d=10, verbose=False)

    monkeypatch.setattr(_r_numerics.shutil, "which", lambda _: "/usr/bin/true")
    with pytest.raises(ValueError, match="non-empty square"):
        _r_numerics.heat_matrix(pd.DataFrame(np.ones((2, 3))), 2.0)
    with pytest.raises(ValueError, match="seed"):
        _r_numerics.alignment(a, a, 2, 2**40)


def test_pipeline_fails_fast_on_duplicate_genes_and_empty_qc():
    df = _synthetic_df(12, 30)
    dup = df.copy()
    dup.index = ["g0", "g0"] + [f"g{i}" for i in range(2, 12)]
    with pytest.raises(ValueError, match="duplicate gene names"):
        core.scTenifoldKnkCUDA(dup, "g0")

    with pytest.raises(ValueError, match="32-bit integer seed"):
        core.scTenifoldKnkCUDA(df, "g0", r_numerics=True, random_state=2**40)

    too_strict = core.scTenifoldKnkCUDA(
        df, "g0", qc_kws={"min_lib_size": 1e9}
    )
    with pytest.raises(ValueError, match="No cells remained"):
        too_strict.prepare()


def test_cli_sanitizes_slash_gene_names_and_omits_index_column(tmp_path):
    df = _synthetic_df(16, 80, seed=31)
    genes = list(df.index)
    genes[0] = "HLA-DRB1/3"
    df.index = genes
    mat_path = tmp_path / "expr.tsv"
    df.to_csv(mat_path, sep="\t")
    out_dir = tmp_path / "out"

    proc = subprocess.run(
        [
            sys.executable, "-m", "virt_knock",
            "-i", str(mat_path),
            "-g", "HLA-DRB1/3",
            "-n", "2", "-c", "40",
            "--min-lib-size", "10",
            "--no-outlier-filter",
            "--min-exp-avg", "0",
            "--min-exp-sum", "0",
            "--no-timestamp",
            "-o", str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    csv_files = list(out_dir.glob("knockout_*_d_regulation.csv"))
    assert len(csv_files) == 1
    out_df = pd.read_csv(csv_files[0])
    assert "Unnamed: 0" not in out_df.columns
    assert list(out_df.columns)[0] == "Gene"


def test_batch_cache_fingerprint_and_manifold_zero_edge_noise():
    spec = importlib.util.spec_from_file_location(
        "batch_tf_knockout",
        REPO_ROOT / "examples" / "batch_tf_knockout.py",
    )
    batch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_mod)

    qc_df = _synthetic_df(15, 40)
    base_kwargs = dict(
        matrix="expr.csv",
        cpm=True,
        pc_method="exact",
        td_method="cp",
        td_k=3,
        td_max_iter=1000,
        n_nets=5,
        n_samp_cells=30,
        n_comp=3,
        q_thresh=0.9,
        strict_lambda=0.0,
        seed=42,
        rng_mode="r",
    )
    h_base = batch_mod._wt_cache_fingerprint(qc_df, SimpleNamespace(**base_kwargs))
    h_seed = batch_mod._wt_cache_fingerprint(
        qc_df, SimpleNamespace(**{**base_kwargs, "seed": 7})
    )
    h_q = batch_mod._wt_cache_fingerprint(
        qc_df, SimpleNamespace(**{**base_kwargs, "q_thresh": 0.95})
    )
    assert len({h_base, h_seed, h_q}) == 3

    # A TF with zero outgoing edges in manifold mode must have all noise distances masked to p=1
    sc = core.scTenifoldKnkCUDA(
        qc_df, None, transcriptome_wide=True, ma_method="manifold", direction=False,
        n_nets=2, n_samp_cells=30, qc_kws={"min_lib_size": 0, "remove_outlier_cells": False,
                                           "min_percent": 0.0, "min_exp_avg": 0.0, "min_exp_sum": 0.0},
    )
    sc.qc_counts = qc_df
    wt = pd.DataFrame(
        np.eye(15, k=1) * 0.4,
        index=qc_df.index,
        columns=qc_df.index,
    )
    wt.loc["g14", :] = 0.0  # g14 has zero outgoing edges
    sc.wt_tensor = wt

    tw = sc.run_transcriptome_wide(target_genes=["g14"])
    noise = float(tw.metadata["noise_levels"].loc["g14"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        d_reg = core.differential_regulation_from_distances(
            tw.distances.loc["g14"],
            gene_names=list(qc_df.index),
            ko_genes=["g14"],
            noise_level=noise,
        )
    assert (d_reg["p-value"] == 1.0).all()


def test_enrichment_handles_all_nan_z_scores_when_gseapy_mocked(monkeypatch, tmp_path):
    monkeypatch.setattr(enrichment, "_HAS_GSEAPY", True)
    dreg = pd.DataFrame({
        "Gene": ["g1", "g2", "g3"],
        "Z": [np.nan, np.nan, np.nan],
        "p-value": [1.0, 1.0, 1.0],
        "adjusted_p-value": [1.0, 1.0, 1.0],
    })
    assert enrichment.run_gsea_prerank(dreg, str(tmp_path), verbose=False) == {}
