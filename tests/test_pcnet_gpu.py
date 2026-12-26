"""GPU-path tests for the exact pcNet (skipped without CUDA)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

from virt_knock.pcnet import pc_network_exact  # noqa: E402


def _counts(n_genes=80, n_cells=60, seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(5.0, size=(n_genes, n_cells)).astype(float)


def test_gpu_matches_cpu_without_prior():
    x = _counts()
    names = [f"g{i}" for i in range(x.shape[0])]
    cpu = pc_network_exact(x, n_comp=3, q=0.8, gene_names=names, device="cpu")
    gpu = pc_network_exact(x, n_comp=3, q=0.8, gene_names=names, device="cuda")
    np.testing.assert_allclose(gpu, cpu, atol=1e-10)


def test_gpu_matches_cpu_with_prior():
    x = _counts(seed=3)
    names = [f"g{i}" for i in range(x.shape[0])]
    prior = pd.DataFrame({"regulators": ["g1", "g2", "g2"],
                          "targets": ["g5", "g7", "g7"]})
    cpu = pc_network_exact(x, n_comp=3, q=0.8, gene_names=names, device="cpu",
                           prior_network=prior)
    gpu = pc_network_exact(x, n_comp=3, q=0.8, gene_names=names, device="cuda",
                           prior_network=prior)
    np.testing.assert_allclose(gpu, cpu, atol=1e-10)


def test_gpu_handles_constant_gene_and_cells_gt_genes():
    x = _counts(40, 90, seed=4)
    x[3, :] = 0.0
    names = [f"g{i}" for i in range(x.shape[0])]
    cpu = pc_network_exact(x, n_comp=3, q=0.9, gene_names=names, device="cpu")
    gpu = pc_network_exact(x, n_comp=3, q=0.9, gene_names=names, device="cuda")
    np.testing.assert_allclose(gpu, cpu, atol=1e-10)
    assert np.all(gpu[3, :] == 0) and np.all(gpu[:, 3] == 0)
