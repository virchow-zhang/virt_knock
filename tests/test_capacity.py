"""Small deterministic checks of the large-memory code paths."""
import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from virt_knock import core, heat, pcnet, tensor


def test_sparse_cp_and_streaming(monkeypatch):
    rng = np.random.default_rng(22)
    mats = [rng.normal(size=(60, 60)) * (rng.random((60, 60)) < .08) for _ in range(4)]
    kwargs = dict(random_state=1, max_iter=35, n_decimal=10, verbose=False)
    ref = tensor.tensor_decompose_cp(mats, **kwargs)
    original = tensor._cp_storage
    for budget, expected in [(90000, torch.sparse_csr), (1, torch.strided)]:
        def forced(arrays, device):
            a, b, norm = original(arrays, device, budget)
            assert a[0].layout == expected
            return a, b, norm
        monkeypatch.setattr(tensor, '_cp_storage', forced)
        actual = tensor.tensor_decompose_cp([csr_matrix(x) for x in mats], **kwargs)
        np.testing.assert_allclose(ref, actual, atol=2e-9, rtol=1e-9)
        assert ref.attrs['cp_iterations'] == actual.attrs['cp_iterations']


def test_order_statistics():
    rng = np.random.default_rng(33)
    for data in [np.zeros(5000), rng.standard_normal(30000),
                 np.tile([0., 1.], 700000), np.arange(10000.)]:
        flat = torch.tensor(data, device=core.DEVICE)
        for q in [0, .5, .9, .999]:
            k = int(q * (len(data) - 1))
            lo, hi = pcnet._bracketed_order_stats(flat, k, k+1)
            np.testing.assert_array_equal([lo.item(),hi.item()], np.partition(data,[k,k+1])[k:k+2])


def test_packing_respects_constant_positions():
    a = torch.tensor([[0., 0., -2.], [0., 0., 0.], [3., 0., 0.]],
                     dtype=torch.float64, device=core.DEVICE)
    used = np.array([False,True,False,True,True,False])
    packed = pcnet._pack_network(a, used)
    dense = np.zeros((6, 6))
    dense[np.ix_(used, used)] = a.cpu().numpy()
    np.testing.assert_array_equal(packed.toarray(),dense)


@pytest.mark.parametrize("t", [0., 5., 20.])
def test_dual_kernel_and_singleton_rows(t):
    x = torch.tensor(np.random.default_rng(55).normal(size=(110,47)),
                     device=core.DEVICE, dtype=torch.float64)
    x -= x.mean(1,keepdim=True)
    x[4] = 0
    mu,sd = x[:,0].abs(), x.std(1)
    sd[4] = float('nan')
    k = heat._heat_kernel_torch(x @ x.T / 46, t)
    for indices in [[[0],[3],[4]], [[1,2],[4,6],[8]]]:
        dual = heat._dual_direction(x,mu,sd,indices,t)
        dense = heat._kernel_effect_torch(k,mu,sd,indices)
        torch.testing.assert_close(dual,dense,atol=2e-12,rtol=1e-10)


def test_partial_directed_solver():
    rng = np.random.default_rng(90)
    x = rng.uniform(-.5,.5,(80,80))
    x = x + x.T
    y = x.copy()
    y[0,:] = 0
    ref = core._dense_alignment(x,y,2,1e-8,False)
    got = core._partial_alignment(x,y,2,1e-8)
    def distance(v):
        return np.linalg.norm(v[:80]-v[80:],axis=1)
    np.testing.assert_allclose(distance(ref),distance(got),rtol=1e-7,atol=1e-10)
