"""Offline CPU regression checks. All expression data are synthetic."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

import virt_knock.core as core
import virt_knock.enrichment as enrich


@pytest.fixture(autouse=True, scope="module")
def cpu():
    device, threads = core.DEVICE, torch.get_num_threads()
    core.DEVICE = torch.device("cpu")
    torch.set_num_threads(1)
    try:
        yield
    finally:
        core.DEVICE = device
        torch.set_num_threads(threads)


@pytest.fixture
def counts():
    return pd.DataFrame(
        np.random.default_rng(12).poisson(50, (40, 30)),
        index=[f"G{i}" for i in range(40)],
        columns=[f"C{i}" for i in range(30)],
    )


def network(counts, cells=None, comp=3):
    return core.build_pc_networks(
        counts, n_nets=1, n_samp_cells=cells, n_comp=comp,
        random_state=42, verbose=False,
    )[0]


def scores(wt, target):
    ko = core.virtual_knockout(wt, [target])
    ma = core.manifold_alignment(wt, ko, d=2, verbose=False)
    return core.differential_regulation(ma, ko_genes=[target]).set_index("Gene")


def test_permutation_invariance(counts):
    wt = core.tensor_decompose_mean([network(counts)], counts.index, verbose=False).T
    first, second = scores(wt, "G0"), scores(wt.iloc[::-1, ::-1], "G0")
    for df in (first, second):
        print("Top 3", df.index[:3].tolist(), "FDR < .05",
              df.index[df["adjusted_p-value"] < .05].tolist(),
              "G0 adjusted p", df.loc["G0", "adjusted_p-value"])
    np.testing.assert_allclose(first.sort_index()["Distance"],
                               second.sort_index()["Distance"], rtol=1e-3, atol=1e-6)


def test_no_change_control(counts):
    wt = core.tensor_decompose_mean([network(counts)], counts.index, verbose=False).T
    wt = wt.iloc[::-1, ::-1]
    target = wt.index[wt.abs().sum(axis=1) == 0][0]
    pd.testing.assert_frame_equal(wt, core.virtual_knockout(wt, [target]))
    with pytest.warns(UserWarning, match="identical"):
        df = scores(wt, target)
    print("No change after KO", target, "top", df.index[0],
          df.iloc[0][["Distance", "adjusted_p-value"]].to_dict())
    assert (df["adjusted_p-value"] == 1).all()
    assert (df["Distance"] == 0).all()


def test_ten_cells_support_three_components(counts):
    assert network(counts, cells=10, comp=3).shape == (40, 40)


def test_component_count_is_honored(counts):
    assert not np.array_equal(network(counts, comp=13), network(counts, comp=20))


def test_ora_respects_requested_adjusted_cutoff(monkeypatch, tmp_path):
    df = pd.DataFrame({"Gene": ["A", "B", "C"], "p-value": [.02, .03, .04],
                       "adjusted_p-value": [.04, .04, .04], "Z": [2., 1., 0.]})
    ora = Mock(return_value={})
    monkeypatch.setattr(enrich, "_HAS_GSEAPY", True)
    monkeypatch.setattr(enrich, "run_gsea_prerank", Mock(return_value={}))
    monkeypatch.setattr(enrich, "run_ora_enrichr", ora)
    enrich.run_enrichment_all(df, str(tmp_path), ora_p_cutoff=.01, verbose=False)
    ora.assert_not_called()


@pytest.fixture
def run_batch(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples" / "batch_tf_knockout.py"
    spec = importlib.util.spec_from_file_location("batch_tf", path)
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    matrix, targets, out = tmp_path/"matrix.csv", tmp_path/"list.txt", tmp_path/"out"
    targets.write_text("G0\n", encoding="utf-8")

    def run(frame, *args):
        frame.to_csv(matrix)
        monkeypatch.setattr(sys, "argv", [
            str(path), "-m", str(matrix), "-o", str(out), "-l", str(targets),
            "-n", "1", "--no-enrich", "--min-lib-size", "0", *args,
        ])
        batch.main()
        return out
    run.batch = batch
    return run


def test_wide_input_keeps_gene_rows(run_batch, counts):
    wide = counts.iloc[:18]
    out = run_batch(wide)
    qc = pd.read_csv(out/"qc_expression_matrix.csv.gz", index_col=0)
    assert "G0" in qc.index


def test_resume_preserves_summary(run_batch, counts):
    out = run_batch(counts)
    before = pd.read_csv(out/"batch_summary.tsv", sep="\t")
    assert before["TF"].tolist() == ["G0"]
    run_batch(counts)
    after = pd.read_csv(out/"batch_summary.tsv", sep="\t")
    pd.testing.assert_frame_equal(before, after)


def test_input_change_invalidates_wt(run_batch, counts):
    out = run_batch(counts)
    before = pd.read_csv(out/"WT_tensor.csv.gz", index_col=0)
    changed = counts.copy()
    changed.iloc[0] = counts.iloc[0].to_numpy()[::-1]
    run_batch(changed)
    after = pd.read_csv(out/"WT_tensor.csv.gz", index_col=0)
    assert not before.equals(after)


def test_full_pipeline_is_order_independent(counts):
    def run(data):
        return core.scTenifoldKnkCUDA(
            data, ["G0"], n_nets=2, n_samp_cells=24, q=.7,
        ).run().set_index("Gene")

    a, b = run(counts), run(counts.iloc[::-1])
    pd.testing.assert_frame_equal(a, b, rtol=1e-7, atol=1e-10)


def test_streaming_average_and_direction(counts):
    args = dict(n_nets=2, n_samp_cells=24, verbose=False)
    nets = core.build_pc_networks(counts, **args)
    expected = np.mean(nets, axis=0)
    expected /= np.abs(expected).max()
    stream = core.iter_pc_networks(counts, **args)
    mean = core.tensor_decompose_mean(stream, counts.index)
    np.testing.assert_allclose(core.prepare_wt(mean).values, expected.T)


def test_cache_recompute_and_enrichment_retry(run_batch, counts, monkeypatch):
    batch = run_batch.batch
    align = Mock(wraps=batch.manifold_alignment)
    monkeypatch.setattr(batch, "manifold_alignment", align)
    original_parse = batch.parse_args

    def parse():
        args = original_parse()
        args.enrich = True
        return args

    monkeypatch.setattr(batch, "parse_args", parse)

    def success(**kwargs):
        Path(kwargs["out_dir"]).mkdir(exist_ok=True)

    mock = Mock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(batch, "run_enrichment_all", mock)
    with pytest.raises(SystemExit, match="Failed TFs"):
        run_batch(counts, "--q-thresh", ".5")
    mock.side_effect = success
    out = run_batch(counts, "--q-thresh", ".5")
    run_batch(counts, "--q-thresh", ".5")
    assert (align.call_count, mock.call_count) == (1, 2)
    assert "OK+ENRICH" in (out / "batch_log.tsv").read_text()
    run_batch(counts, "--q-thresh", ".5", "--force-wt")
    run_batch(counts, "--q-thresh", ".5", "--ma-dim", "3")
    run_batch(counts, "--q-thresh", ".6")
    assert (align.call_count, mock.call_count) == (4, 5)


def test_invalid_rank_and_labels(counts):
    with pytest.raises(ValueError, match="n_comp"):
        network(counts, cells=5, comp=5)
    with pytest.raises(ValueError, match="paired"):
        core.differential_regulation(pd.DataFrame([0, 1], index=["X_A", "Y_B"]))


def test_iterative_modes_satisfy_directed_eigenproblem():
    n = 260
    rng = np.random.default_rng(1)
    x = np.zeros((n, n), dtype=np.float32)
    x[:, :8] = rng.uniform(-.8, .6, size=(n, 8))
    np.fill_diagonal(x, 0)
    y = x.copy()
    y[0] = 0
    vectors = core._directed_modes(x, y, 2, 1e-8)
    mu = .9 * (n + (x.sum(dtype=float) + y.sum(dtype=float)) / (2*n))
    w = -np.block([[x.astype(float)+1, np.eye(n)*mu],
                   [np.eye(n)*mu, y.astype(float)+1]])
    np.fill_diagonal(w, 0)
    np.fill_diagonal(w, -w.sum(axis=0))
    for v in vectors.T:
        mv = w @ v
        eigenvalue = np.vdot(v, mv)
        assert eigenvalue.real > 1e-8
        assert np.linalg.norm(mv - eigenvalue * v) < 1e-8


def test_cli_all_cells_and_unknown_genes(tmp_path, counts, monkeypatch):
    from virt_knock import cli
    path = tmp_path / "data.tsv"
    counts.to_csv(path, sep="\t")
    args = ["virt_knock", "-i", str(path), "-o", str(tmp_path), "--all-cells"]
    monkeypatch.setattr(sys, "argv", args + ["-g", "G0"])
    cli.main()
    (output,) = tmp_path.glob("G0_n1_*/knockout_G0_d_regulation.csv")
    assert pd.read_csv(output).shape == (40, 7)
    monkeypatch.setattr(sys, "argv", args + ["-g", "G0,missing"])
    with pytest.raises(SystemExit):
        cli.main()


def test_qc_inclusive_cutoffs_and_missing_counts():
    data = pd.DataFrame([[25, 0], [0, 25]], index=["A", "B"])
    qc = core.run_qc(data, min_lib_size=25, min_percent=.5)
    pd.testing.assert_frame_equal(qc, data)
    with pytest.raises(ValueError, match="finite"):
        core.run_qc(data.astype(float).replace(25, np.nan))


def test_enrichment_failure_is_visible(monkeypatch, tmp_path):
    monkeypatch.setattr(enrich, "_HAS_GSEAPY", True)
    fake = Mock()
    fake.prerank.side_effect = RuntimeError("offline")
    monkeypatch.setattr(enrich, "gp", fake, raising=False)
    df = pd.DataFrame({"Gene": ["A", "B"], "Z": [1., -1.]})
    with pytest.raises(RuntimeError, match="offline"):
        enrich.run_gsea_prerank(df, str(tmp_path), libraries=["test"], verbose=False)


def test_gram_tail_batch_and_rank_deficiency():
    rng = np.random.default_rng(512)
    x = rng.poisson(50, (70, 10)).astype(np.float32)
    x[1] = 0
    x[2] = x[3]
    x[:, 6:] = x[:, :4]
    df = pd.DataFrame(x)
    kwargs = dict(n_nets=1, n_samp_cells=None, n_comp=3, q=0, verbose=False)
    ref, = core.build_pc_networks(df, **kwargs)
    got, = core.build_pc_networks(df, pc_solver="gram", **kwargs)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(np.diag(got), 0.)
    np.testing.assert_allclose(ref, got, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="pc_solver"):
        core.build_pc_networks(df, pc_solver="unknown", **kwargs)
