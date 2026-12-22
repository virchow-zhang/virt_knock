"""Optional CPU eigensolvers for comparisons sensitive to round-off.

Only dense numeric matrices cross the subprocess boundary. No R pipeline,
reference results, cell indices or initial factors are required here.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd


_SOLVE = r"""
a <- commandArgs(TRUE)
n <- as.integer(a[1])
read_square <- function(file) {
    matrix(readBin(file, "double", n=n*n, size=8L, endian="little"), n, n)
}
x <- read_square("x.bin")
if (a[2] == "heat") {
    time <- as.numeric(a[3])
    diag(x) <- 0
    spec <- eigen((x+t(x))/2, symmetric=TRUE)
    scale <- max(spec$values)
    if (!is.finite(scale) || scale <= 0) stop("nonpositive spectrum")
    weights <- exp(time * (spec$values / scale - 1))
    answer <- spec$vectors %*% (weights * t(spec$vectors))
} else {
    d <- as.integer(a[3])
    set.seed(as.integer(a[4]))
    if (requireNamespace("RhpcBLASctl", quietly=TRUE)) {
        RhpcBLASctl::omp_set_num_threads(1)
        RhpcBLASctl::blas_set_num_threads(1)
    }
    x <- x + 1
    y <- read_square("y.bin") + 1
    cross <- diag(0.9 * (sum(x)+sum(y))/(2*n), n)
    lap <- -rbind(cbind(x,cross), cbind(cross,y))
    diag(lap) <- 0
    diag(lap) <- -colSums(lap)
    spec <- RSpectra::eigs(lap, k=2*d, which="SR")
    vals <- Re(spec$values)
    ids <- order(vals)
    ids <- ids[vals[ids] > 1e-8]
    if (length(ids) < d) stop("too few nonzero modes")
    answer <- Re(spec$vectors[,ids[seq_len(d)],drop=FALSE])
}
writeBin(as.double(answer), "out.bin", size=8L, endian="little")
"""


def _solve(x, y, value, seed):
    exe = os.getenv('RSCRIPT') or shutil.which('Rscript')
    if not exe:
        raise RuntimeError("r_numerics=True requires Rscript on PATH or RSCRIPT")
    n = len(x)
    mode = "heat" if y is None else "manifold"
    with tempfile.TemporaryDirectory(prefix="vknock-") as folder:
        work = Path(folder)
        for name, frame in [('x', x), ('y', y)]:
            if frame is not None:
                frame.to_numpy(dtype='<f8').T.tofile(work / (name + '.bin'))
        done = subprocess.run([exe, "--vanilla", "-", str(n), mode, str(value), str(seed)],
                              cwd=work, input=_SOLVE, text=True, capture_output=True,
                              errors="replace")
        if done.returncode:
            raise RuntimeError(f"R {mode} eigensolver failed: {done.stderr.strip()}")
        data = np.fromfile(work/'out.bin', dtype='<f8')
    shape = (n,n) if y is None else (2*n,int(value))
    if data.size != shape[0]*shape[1] or not np.isfinite(data).all():
        raise RuntimeError("Invalid R eigensolver output")
    return data.reshape(shape, order='F')


def heat_matrix(wt, t):
    if not np.isfinite(t) or t < 0:
        raise ValueError("Heat time must be finite and nonnegative")
    return pd.DataFrame(_solve(wt, None, t, 1), index=wt.index, columns=wt.index)


def alignment(wt, ko, d, seed):
    labels = [f"{prefix}_{g}" for prefix in ("X", "Y") for g in wt.index]
    return pd.DataFrame(_solve(wt, ko, d, seed), index=labels,
                        columns=[f"NLMA_{i+1}" for i in range(d)])
