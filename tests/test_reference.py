"""Cross-checks against fixed R outputs, including the direction of KO edges."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import virt_knock.core as core

REF = Path(__file__).with_name("reference")


def load(name):
    return pd.read_csv(REF / (name + ".csv"), index_col=0)


@pytest.mark.parametrize("solver", ["svd", "gram"])
def test_pc_with_full_projection(monkeypatch, solver):
    monkeypatch.setattr(core, "DEVICE", core.torch.device("cpu"))
    net, = core.build_pc_networks(load("counts"), n_nets=1, n_samp_cells=None,
                                  q=0, n_comp=3, verbose=False, pc_solver=solver)
    error = np.abs(net - load("pc").values).max()
    print("PC max absolute error", error)
    assert error < 5e-5


def compare(wt, target, ref, z_atol=1e-10):
    ma = core.manifold_alignment(wt, core.virtual_knockout(wt, [target]), verbose=False)
    result = core.differential_regulation(ma, ko_genes=[target]).set_index("Gene")
    assert result.index.tolist() == ref.index.tolist()
    for actual, expected in zip(["Distance", "FC", "p-value", "adjusted_p-value", "Z"],
                                ["distance", "FC", "p.value", "p.adj", "Z"]):
        print(actual, "max absolute error", abs(result[actual] - ref[expected]).max())
        atol = z_atol if actual == "Z" else 1e-10
        np.testing.assert_allclose(result[actual], ref[expected], rtol=1e-7, atol=atol)
    assert result.index[result["adjusted_p-value"] < .05].tolist() == ref.index[ref["p.adj"] < .05].tolist()


def test_r_directed_alignment_and_scores():
    compare(core.prepare_wt(load("pc")), "G01", load("dr"))


@pytest.mark.skipif(not core.torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("solver", ["svd", "gram"])
def test_cuda_pc_with_full_projection(monkeypatch, solver):
    monkeypatch.setattr(core, "DEVICE", core.torch.device("cuda"))
    net, = core.build_pc_networks(load("counts"), n_nets=1, n_samp_cells=None,
                                  q=0, n_comp=3, verbose=False, pc_solver=solver)
    np.testing.assert_allclose(net, load("pc"), atol=5e-5, rtol=1e-4)


def test_r_matrix_free_alignment():
    ref = load("dr_sparse")
    labels = ref.index.sort_values()
    edges = pd.read_csv(REF / "edges.csv")
    matrix = np.zeros((len(labels), len(labels)))
    matrix[edges.i - 1, edges.j - 1] = edges.value
    wt = pd.DataFrame(matrix, index=labels, columns=labels)
    # Several distances are ~5e-15. The fitted power amplifies solver
    # roundoff there. Test Z on the exact R distances separately below.
    compare(wt, "G003", ref, z_atol=0.01)


def test_r_transformation_given_identical_distances():
    ref = load("dr_sparse")
    coords = pd.DataFrame(
        np.r_[np.zeros(len(ref)), ref["distance"].values],
        index=[f"{side}_{g}" for side in ("X", "Y") for g in ref.index],
    )
    result = core.differential_regulation(coords, ko_genes=["G003"]).set_index("Gene")
    np.testing.assert_allclose(result.loc[ref.index, "Z"], ref["Z"], rtol=1e-10, atol=1e-10)
