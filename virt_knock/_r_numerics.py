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


def _validate_square_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if frame.ndim != 2 or frame.shape[0] != frame.shape[1] or frame.shape[0] == 0:
        raise ValueError(f"'{name}' must be a non-empty square matrix")
    names = list(frame.index)
    cols = list(frame.columns)
    if cols != names:
        if len(cols) == len(names) and set(cols) == set(names):
            frame = frame.loc[names, names]
        else:
            raise ValueError(f"'{name}' must have identical row and column names")
    arr = frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values")
    return frame


def _solve(x, y, value, seed):
    exe = os.getenv('RSCRIPT') or shutil.which('Rscript')
    if not exe:
        raise RuntimeError("r_numerics=True requires Rscript on PATH or RSCRIPT")
    n = len(x)
    mode = "heat" if y is None else "manifold"
    if mode == "manifold":
        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or not (-2147483647 <= int(seed) <= 2147483647)
        ):
            raise ValueError(
                "R eigensolver seed must be an integer in [-2147483647, 2147483647]"
            )
    with tempfile.TemporaryDirectory(prefix="vknock-") as folder:
        work = Path(folder)
        for name, frame in [('x', x), ('y', y)]:
            if frame is not None:
                frame.to_numpy(dtype='<f8').T.tofile(work / (name + '.bin'))
        done = subprocess.run([exe, "--vanilla", "-", str(n), mode, str(value), str(int(seed))],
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
    if isinstance(t, (bool, np.bool_)) or not np.isfinite(t) or t < 0:
        raise ValueError("Heat time must be finite and nonnegative")
    wt = _validate_square_frame(wt, "wt")
    return pd.DataFrame(_solve(wt, None, float(t), 1), index=wt.index, columns=wt.index)


def alignment(wt, ko, d, seed):
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) < 1:
        raise ValueError("Embedding dimension 'd' must be a positive integer")
    wt = _validate_square_frame(wt, "wt")
    ko = _validate_square_frame(ko, "ko")
    shared = [g for g in wt.index if g in set(ko.index)]
    if not shared:
        raise ValueError("No shared genes between WT and KO tensors")
    if list(wt.index) != shared:
        wt = wt.loc[shared, shared]
    if list(ko.index) != shared:
        ko = ko.loc[shared, shared]
    d = int(d)
    labels = [f"{prefix}_{g}" for prefix in ("X", "Y") for g in shared]
    return pd.DataFrame(_solve(wt, ko, d, seed), index=labels,
                        columns=[f"NLMA_{i+1}" for i in range(d)])
