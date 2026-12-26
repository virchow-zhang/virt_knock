"""Direct R 3.6+ RNG oracle tests. No draws are supplied to the pipeline."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from virt_knock._rng import RStream, make_stream


def test_known_r_seed_and_global_state():
    before = np.random.get_state()
    rng = RStream(1)
    actual = np.r_[rng.indices(11769, 3), rng.indices(11769, 7)]
    np.testing.assert_array_equal(actual + 1,
        [1017, 8004, 4775, 10369, 9725, 10539, 8462, 4050, 11571, 8789])
    values = RStream(1).normal_matrix(3, 2)
    np.testing.assert_allclose(values.ravel(order='F'), [
        -.62645381074233242, .18364332422208224, -.83562861241004716,
        1.59528080213779155, .32950777181536051, -.82046838411801526,
    ], atol=1e-15, rtol=0)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize('seed', [0, -42, 1, 42, 2026, 2147483647])
def test_against_rscript(tmp_path, seed):
    exe = os.getenv('RSCRIPT') or shutil.which('Rscript')
    if not exe:
        pytest.skip('Rscript unavailable')
    code = """
    seed <- as.integer(commandArgs(TRUE)[1])
    set.seed(seed)
    draws <- unlist(lapply(c(1,2,3,16,17,11769,65536,65537,131072), function(n)
        sample.int(n, 500, replace=TRUE)))
    draws <- c(draws, sample.int(103, 101, replace=FALSE))
    writeBin(as.integer(draws), "indices.bin", size=4, endian="little")
    set.seed(seed)
    writeBin(rnorm(6150), "normal.bin", size=8, endian="little")
    """
    subprocess.run([exe, '--vanilla', '-', str(seed)], cwd=tmp_path,
                   input=code, text=True, check=True)
    rng = RStream(seed)
    samples = [rng.indices(n, 500) for n in (1,2,3,16,17,11769,65536,65537,131072)]
    samples.append(rng.choice(103, 101, replace=False))
    np.testing.assert_array_equal(np.concatenate(samples)+1,
                                  np.fromfile(tmp_path/'indices.bin',dtype='<i4'))
    rng = RStream(seed)
    normals = [rng.normal_matrix(n,3).ravel(order='F') for n in (1024,1024,2)]
    np.testing.assert_allclose(np.concatenate(normals),
        np.fromfile(tmp_path/'normal.bin',dtype='<f8'), atol=5e-15,rtol=1e-15)


def test_modes():
    for bad in [2**31, -2**31, 1.25, '42', False]:
        with pytest.raises(ValueError):
            RStream(bad)
    with pytest.raises(ValueError):
        make_stream(42,'unsupported')
    np.testing.assert_array_equal(make_stream(17,'numpy').random(100),
                                  np.random.default_rng(17).random(100))
    generator = np.random.default_rng(17)
    assert make_stream(generator,'r') is generator

def test_r_numerics_requires_executable(monkeypatch):
    import pandas as pd
    from virt_knock import _r_numerics
    monkeypatch.delenv("RSCRIPT", raising=False)
    monkeypatch.setattr(_r_numerics.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match='Rscript'):
        _r_numerics.heat_matrix(pd.DataFrame(np.eye(4)), 2)


def test_r_eigen_interface(tmp_path):
    import pandas as pd
    from virt_knock import _r_numerics
    exe = os.getenv('RSCRIPT') or shutil.which('Rscript')
    if not exe:
        pytest.skip("Rscript unavailable")
    frame = pd.DataFrame([[0., 1.],[1., 0.]], index=['a','b'], columns=['a','b'])
    h = _r_numerics.heat_matrix(frame, 2.)
    expected = np.array([[1.,1.],[1.,1.]]) / 2 + np.exp(-4.) * np.array([[1.,-1.],[-1.,1.]]) / 2
    np.testing.assert_allclose(h, expected, atol=1e-14, rtol=0)
    assert list(h.index) == list(h.columns) == ['a','b']
