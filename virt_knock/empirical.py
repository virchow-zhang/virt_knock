"""Efron's empirical null distribution for z-scores (a ``locfdr`` port).

``scTenifoldKnk::dRegulation(empiricalNull = TRUE)`` replaces the theoretical
chi-square null of the differential-regulation p-values by an empirical normal
null estimated from the bulk of the observed z-scores (Efron 2004).  The R code
is::

    eNull  <- locfdr::locfdr(zScores, plot = 0)
    delta  <- eNull$fp0["mlest", "delta"]
    sigma  <- eNull$fp0["mlest", "sigma"]
    pValue <- pnorm((zScores - delta) / sigma, lower.tail = FALSE)

This module reproduces that computation in pure numpy/scipy (no rpy2, no R at
runtime) so that the Python port of scTenifoldKnk returns the same delta, sigma
and p-values as the R implementation.

What exactly is ported
----------------------
The reference is CRAN package **locfdr 1.1-8** (the current CRAN release of
Efron's package).  Only the "MLE" empirical null is ported, because that is the
only estimate ``dRegulation`` reads:

* ``locfdr:::locmle()`` -- the two-parameter (delta, sigma) maximum-likelihood
  fit to a *central region* of the z-scale, including its exact fixed-point
  iteration (``Jmle = 35`` iterations, step tolerance ``ep = 1e-5``, the
  ``bett[2] >= 0`` failure rule), the truncated-normal moment integrals
  ``H0..H4`` built from the Pascal-triangle matrix ``I``, and the
  ``that = N0 / N`` central-mass correction.
* The ``mlest`` block of ``locfdr()`` (R/locfdr.R): the default
  ``nulltype = 1`` two-stage call.  Stage 1 selects the central region
  ``c(median(z), b * sc)`` (with ``sc = IQR(z) / (2 * qnorm(0.75))`` and
  ``b = 4.3 * exp(-0.26 * log10(N))``) and provides starting values; stage 2
  re-runs the MLE on ``c(delta_1, b * sigma_1)`` starting from
  ``(delta_1, sigma_1)``.  The ``N > 500000`` special case (wider-to-default
  interval and ``b = 1``) is reproduced as well.

Deviations from the R package
-----------------------------
The point estimates returned by ``fp0["mlest", c("delta", "sigma")]`` do not
depend on anything else in ``locfdr()``, so the following parts are deliberately
not ported:

* the 120-bin histogram, the Poisson GLM of the histogram counts on a natural
  spline basis (``ns(x, df = 7) -> f``), and the central-matching ("cmest")
  estimates -- these only feed the FDR curves, ``p0`` diagnostics and the
  accuracy/influence outputs;
* the standard errors ``fp0["mleSD", ]`` and ``loccov()`` covariance output;
* ``p0`` itself is computed internally (``that / H0``) but not exposed, because
  ``dRegulation`` never uses it.

The only numerical substitutions are ``dnorm``/``pnorm`` -> the mathematically
equivalent ``exp(-x^2/2)/sqrt(2*pi)`` and ``scipy.special.ndtr`` (both accurate
to ~1e-16, far below the 1e-5 convergence tolerance), and R's ``solve()`` ->
``numpy.linalg.solve`` with R's singularity guard (reciprocal condition number
below ``eps`` is treated as failure).  R's default ``median``/``quantile`` are
type-7 (``np.median`` / ``np.quantile(..., method="linear")``), ``qnorm(0.75)``
is used as a literal constant.  All of this keeps parity at ~1e-13 or better
(see ``tests/test_empirical.py``).

Degenerate inputs
-----------------
``fit_empirical_null`` never raises for degenerate *data*: with fewer than four
observations, a zero inter-quartile range (including an all-equal vector), or a
failed/non-converged MLE it returns ``delta = sigma = nan`` and
``empirical_null_pvalues`` then returns all-NaN.  Non-finite input values are a
programming error and raise ``ValueError``.  An unknown ``method`` raises
``ValueError`` as well.

Public API
----------
``fit_empirical_null(z, method="locfdr")``
    ``{"delta": float, "sigma": float, "method": str}``.
``empirical_null_pvalues(z, method="locfdr")``
    Upper-tail p-values ``P[Z > z]`` under ``N(delta, sigma^2)``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from scipy import special

__all__ = ["fit_empirical_null", "empirical_null_pvalues"]

#: R's ``qnorm(0.75)``, used for the IQR-based scale of the central region.
_QNORM_75 = 0.6744897501960817

#: locfdr::locmle() iteration limits (R defaults).
_JMLE = 35
_EP = 1e-5

#: Minimum sample size accepted by the locfdr MLE branch.  With fewer points the
#: 120-bin histogram behind the R routine has (almost) no observations per bin
#: and the central-region moment system is meaningless.  Below this threshold
#: the locfdr method reports NaN instead of a spurious fit.
_MIN_LOCFDR_N = 4

#: Lower bound on the reciprocal condition number, matching R's ``solve()``
#: singularity test (LAPACK dgesv refuses when rcond < eps).
_RCOND_EPS = np.finfo(np.float64).eps

#: Consistency constant of R's ``mad()``.
_MAD_CONSTANT = 1.4826

_METHODS = ("locfdr", "robust")


def _dnorm(x: float) -> float:
    """R's ``dnorm(x)`` for a scalar (standard normal density)."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _pascal5() -> np.ndarray:
    """The 5x5 lower-triangular Pascal matrix ``I[i, j] = choose(i, j)``.

    In ``locmle()`` it is built by ``I[i + 1, 0:(i + 1)] = choose(i, 0:i)``;
    R drops the zero column index, which leaves exactly this matrix.
    """
    out = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(i + 1):
            out[i, j] = float(math.comb(i, j))
    return out


_PASCAL5 = _pascal5()


def _check_rcond(matrix: np.ndarray) -> bool:
    """True when ``matrix`` is comfortably invertible (R's ``solve`` guard)."""
    try:
        rcond = 1.0 / np.linalg.cond(matrix)
    except (np.linalg.LinAlgError, ValueError):
        return False
    return bool(np.isfinite(rcond) and rcond >= _RCOND_EPS)


def _locmle(
    z: np.ndarray,
    xlim: tuple[float, float],
    d: float = 0.0,
    s: float = 1.0,
    Jmle: int = _JMLE,
    ep: float = _EP,
) -> np.ndarray:
    """Port of ``locfdr:::locmle`` (R/locfns.R), point estimates only.

    Returns the 6-vector ``c(delta, sigma, p0, sd.delta, sd.sigma, sd.p0)`` that
    R's ``locmle`` returns (its ``mle`` object after reordering); the last three
    entries are ``nan`` because the standard errors are not ported.  All-MLE
    failure (``bett[2] >= 0``, non-finite intermediate, singular moment matrix)
    is reported as a NaN vector, matching R's ``mle = rep(NA, 6)``.
    """
    z = np.asarray(z, dtype=np.float64).ravel()
    N = int(z.size)
    nan = np.full(6, np.nan, dtype=np.float64)

    aorig = float(xlim[0]) - float(xlim[1])
    borig = float(xlim[0]) + float(xlim[1])
    z0 = z[(z >= aorig) & (z <= borig)]
    N0 = int(z0.size)
    if N0 == 0:
        return nan

    # Y = (mean(z0), mean(z0^2)), that = N0 / N  (central-region moments)
    Y = np.array([float(z0.mean()), float(np.mean(z0 * z0))], dtype=np.float64)
    that = N0 / N

    bett = np.array([d / s**2, -1.0 / (2.0 * s**2)], dtype=np.float64)
    for jj in range(1, Jmle + 1):
        bet = np.array([d / s**2, -1.0 / (2.0 * s**2)], dtype=np.float64)

        aa = (aorig - d) / s
        bb = (borig - d) / s
        H0 = special.ndtr(bb) - special.ndtr(aa)
        fa = _dnorm(aa)
        fb = _dnorm(bb)
        H1 = fa - fb
        H2 = H0 + aa * fa - bb * fb
        H3 = (2.0 + aa * aa) * fa - (2.0 + bb * bb) * fb
        H4 = 3.0 * H0 + (3.0 * aa + aa**3) * fa - (3.0 * bb + bb**3) * fb
        H = np.array([H0, H1, H2, H3, H4], dtype=np.float64)

        # Moment matrix: I[i, j] = choose(i, j) * r^(i-j) * s^i  (r = d / s),
        # i.e. R's  I = u1 * (I * r^pmax(row-col, 0)).
        r = d / s
        I = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(i + 1):
                I[i, j] = _PASCAL5[i, j] * (r ** (i - j)) * (s**i)
        E = (I @ H) / H0

        # mu = (E1, E2); V = covariance of (z, z^2)
        mu = np.array([E[1], E[2]], dtype=np.float64)
        V = np.array(
            [
                [E[2] - E[1] * E[1], E[3] - E[1] * E[2]],
                [E[3] - E[1] * E[2], E[4] - E[2] * E[2]],
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(V)) or not _check_rcond(V):
            return nan
        try:
            sol = np.linalg.solve(V, Y - mu)
        except np.linalg.LinAlgError:
            return nan
        if not np.all(np.isfinite(sol)):
            return nan

        bett = bet + sol / (1.0 + 1.0 / jj**2)
        if bett[1] > 0:
            bett = bet + 0.1 * sol / (1.0 + 1.0 / jj**2)
        if not np.all(np.isfinite(bett)):
            return nan
        if bett[1] >= 0:
            return nan
        d = -bett[0] / (2.0 * bett[1])
        s = 1.0 / math.sqrt(-2.0 * bett[1])
        if math.sqrt(float(np.sum((bett - bet) ** 2))) < ep:
            break

    if not np.all(np.isfinite([d, s])) or s <= 0:
        return nan

    # p0 = that / H0 at the final (delta, sigma) -- kept for fidelity with R,
    # though dRegulation only consumes delta and sigma.
    aa = (aorig - d) / s
    bb = (borig - d) / s
    H0 = special.ndtr(bb) - special.ndtr(aa)
    p0 = that / H0
    return np.array([d, s, p0, np.nan, np.nan, np.nan], dtype=np.float64)


def _locfdr_mlest(z: np.ndarray) -> np.ndarray:
    """The ``nulltype = 1`` ``mlest`` branch of ``locfdr()``.

    Returns ``c(delta, sigma, p0, nan, nan, nan)`` or an all-NaN vector if the
    first or the second ``locmle()`` call fails (R then leaves
    ``fp0["mlest", ]`` at ``NA``).
    """
    nan = np.full(6, np.nan, dtype=np.float64)
    N = int(z.size)

    # b = 4.3 * exp(-0.26 * log(N, 10)); central region from median and IQR.
    b = 4.3 * math.exp(-0.26 * math.log10(N))
    med = float(np.median(z))
    q25, q75 = (float(v) for v in np.quantile(z, [0.25, 0.75]))
    sc = (q75 - q25) / (2.0 * _QNORM_75)
    if not np.isfinite(sc) or sc <= 0:
        # Zero IQR (e.g. an all-equal vector): the central region degenerates to
        # a point and R's locmle() ends in NA as well.
        return nan

    mle = _locmle(z, (med, b * sc))
    if N > 500000:
        # R: a wider-than-optimal interval was used above; redo with c(med, sc)
        # (and use b = 1 in the second stage).
        mle = _locmle(z, (med, sc))
        b = 1.0
    if not np.isfinite(mle[0]):
        return nan

    # Second stage: re-estimate on c(delta, b * sigma) from (delta, sigma).
    return _locmle(z, (mle[0], b * mle[1]), d=mle[0], s=mle[1])


def _as_1d_float(z: Iterable[float]) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    arr = arr.ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError("z-scores must all be finite")
    return arr


def _fit_locfdr(z: np.ndarray) -> tuple[float, float]:
    """(delta, sigma) from the locfdr MLE branch, or (nan, nan)."""
    if z.size < _MIN_LOCFDR_N:
        return float("nan"), float("nan")
    mle = _locfdr_mlest(z)
    delta, sigma = float(mle[0]), float(mle[1])
    if not (np.isfinite(delta) and np.isfinite(sigma)) or sigma <= 0:
        return float("nan"), float("nan")
    return delta, sigma


def _fit_robust(z: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 * MAD) -- the fallback null, as R's ``mad()``."""
    if z.size == 0:
        return float("nan"), float("nan")
    delta = float(np.median(z))
    sigma = _MAD_CONSTANT * float(np.median(np.abs(z - delta)))
    if not (np.isfinite(delta) and np.isfinite(sigma)) or sigma <= 0:
        return float("nan"), float("nan")
    return delta, sigma


def fit_empirical_null(z: Iterable[float], method: str = "locfdr") -> dict[str, Any]:
    """Fit Efron's empirical null to z-scores.

    Parameters
    ----------
    z
        One-dimensional array of z-scores.  All values must be finite.
    method
        ``"locfdr"`` (default) ports the maximum-likelihood empirical null of
        ``locfdr::locfdr(z, plot = 0)`` -- the same routine
        ``scTenifoldKnk::dRegulation(empiricalNull = TRUE)`` uses.
        ``"robust"`` is the cheap fallback ``delta = median(z)``,
        ``sigma = 1.4826 * mad(z)`` (median absolute deviation, the
        consistency constant of R's ``mad()``).

    Returns
    -------
    dict
        ``{"delta": float, "sigma": float, "method": method}``.  ``delta`` and
        ``sigma`` are ``nan`` when the data are degenerate (fewer than four
        observations for ``"locfdr"``, zero inter-quartile range / all-equal
        input, or a failed MLE).  A caller that wants a guaranteed finite null
        can fall back to ``method="robust"`` explicitly; nothing is switched
        silently here.

    Raises
    ------
    ValueError
        If ``method`` is unknown, or if ``z`` contains non-finite values.
    """
    if method not in _METHODS:
        raise ValueError(
            f"unknown empirical-null method {method!r}; expected one of {_METHODS}"
        )
    arr = _as_1d_float(z)
    if method == "locfdr":
        delta, sigma = _fit_locfdr(arr)
    else:
        delta, sigma = _fit_robust(arr)
    return {"delta": delta, "sigma": sigma, "method": method}


def empirical_null_pvalues(
    z: Iterable[float], method: str = "locfdr"
) -> np.ndarray:
    """Upper-tail p-values under the fitted empirical null.

    Computes ``pnorm((z - delta) / sigma, lower.tail = FALSE)`` exactly as
    ``scTenifoldKnk::dRegulation`` does with the empirical null, i.e.
    ``P[Z > z]`` for ``Z ~ N(delta, sigma^2)``.  The result is a one-dimensional
    array aligned with the flattened (``ravel``-ed) input, so for the usual
    1-D ``z`` vector it has exactly the input shape; every entry is NaN when
    the fit returned NaN.

    Raises
    ------
    ValueError
        If ``method`` is unknown, or if ``z`` contains non-finite values.
    """
    arr = _as_1d_float(z)
    fit = fit_empirical_null(arr, method=method)
    delta, sigma = fit["delta"], fit["sigma"]
    if not (np.isfinite(delta) and np.isfinite(sigma)) or sigma <= 0:
        return np.full(arr.shape, np.nan, dtype=np.float64)
    x = (arr - delta) / sigma
    # scipy.special.ndtr(-x) evaluates the upper tail accurately, like R's
    # pnorm(..., lower.tail = FALSE).
    return special.ndtr(-x)
