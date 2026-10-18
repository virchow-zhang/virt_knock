"""Tests for :mod:`virt_knock.empirical` -- the ``locfdr`` empirical-null port.

The reference values come from the actual R code used by
``scTenifoldKnk::dRegulation(empiricalNull = TRUE)``::

    eNull <- locfdr::locfdr(zScores, plot = 0)
    delta <- eNull$fp0["mlest", "delta"]
    sigma <- eNull$fp0["mlest", "sigma"]
    p     <- pnorm((zScores - delta) / sigma, lower.tail = FALSE)

The R-parity test runs ``Rscript`` once for all z-vectors.  It uses the
``locfdr`` package when it is installed (a private library such as
``<workspace>\\_rlib`` is picked up automatically) and otherwise ``source()``s
the extracted CRAN sources; set ``LOCFDR_R_DIR`` to a directory containing
``locfdr.R`` + ``locfns.R`` (or their ``R/`` parent) and/or ``LOCFDR_RLIB`` to
the R library holding an installed ``locfdr`` to override the defaults.  When
neither R nor the locfdr code is available the parity tests are skipped; the
pure-Python tests always run.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import special

from virt_knock.empirical import empirical_null_pvalues, fit_empirical_null

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Tolerance required by the task for the Python <-> R comparison.
_R_ATOL = 1e-8

#: Names of the z-vectors compared against R (built by ``_z_cases()``).
_CASE_NAMES = [
    "mixed_null_alt",     # 90% N(0,1) + 10% N(3,1)
    "skewed_alt",         # right-skewed alternatives (scaled chi-square)
    "heavy_tailed",       # alternatives from a heavy-tailed t distribution
    "shifted_scaled_null",  # null N(1.5, 1.3^2): delta != 0, sigma != 1
    "negative_delta",     # null N(-0.7, 0.85^2), a few large effects
    "pure_null",          # every z from N(0,1)
    "small_mixed",        # n = 250, mixed
    "wide_null",          # null N(0.2, 1.6^2) + negative-effects tail
]


def _z_cases() -> dict[str, np.ndarray]:
    """Deterministic z-vectors covering the shapes locfdr cares about."""
    rng = np.random.default_rng(20240601)
    return {
        "mixed_null_alt": np.r_[rng.normal(0, 1, 900), rng.normal(3, 1, 100)],
        "skewed_alt": np.r_[rng.normal(0, 1, 800), 0.7 + 0.5 * rng.chisquare(3, 200)],
        "heavy_tailed": np.r_[rng.normal(0, 1, 900), 2.0 + rng.standard_t(3, 100)],
        "shifted_scaled_null": np.r_[
            rng.normal(1.5, 1.3, 950), rng.normal(7.0, 0.8, 50)
        ],
        "negative_delta": np.r_[rng.normal(-0.7, 0.85, 500), rng.normal(3, 1, 50)],
        "pure_null": rng.normal(0, 1, 1000),
        "small_mixed": np.r_[rng.normal(0, 1, 200), rng.normal(4, 1, 50)],
        "wide_null": np.r_[rng.normal(0.2, 1.6, 700), rng.normal(-3.5, 1.0, 300)],
    }


# ---------------------------------------------------------------------------
# R harness
# ---------------------------------------------------------------------------


def _as_source_dir(path: Path) -> Path | None:
    """Return the directory holding ``locfdr.R`` and ``locfns.R``, if any."""
    for candidate in (path, path / "R", path / "locfdr" / "R"):
        if (candidate / "locfdr.R").is_file() and (candidate / "locfns.R").is_file():
            return candidate.resolve()
    return None


def _locfdr_source_dir() -> Path | None:
    """Locate the extracted locfdr R sources (``LOCFDR_R_DIR`` overrides)."""
    env = os.environ.get("LOCFDR_R_DIR")
    if env:
        return _as_source_dir(Path(env))
    for candidate in (
        REPO_ROOT.parent / "_rlib" / "locfdr_src" / "R",
        REPO_ROOT / "_rlib" / "locfdr_src" / "R",
        Path(os.environ.get("TEMP", ".")) / "locfdr" / "R",
    ):
        found = _as_source_dir(candidate)
        if found is not None:
            return found
    return None


def _locfdr_rlib() -> Path | None:
    """Locate an R library with an installed locfdr (``LOCFDR_RLIB`` overrides)."""
    env = os.environ.get("LOCFDR_RLIB")
    candidates = [Path(env)] if env else [
        REPO_ROOT.parent / "_rlib",
        REPO_ROOT / "_rlib",
    ]
    for candidate in candidates:
        if (candidate / "locfdr" / "DESCRIPTION").is_file():
            return candidate.resolve()
    return None


_R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]; src <- args[2]; rlib <- args[3]; n <- as.integer(args[4])
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
use_pkg <- requireNamespace("locfdr", quietly = TRUE)
if (use_pkg) {
  runner <- locfdr::locfdr
} else {
  if (!nzchar(src) || !file.exists(file.path(src, "locfdr.R")) ||
      !file.exists(file.path(src, "locfns.R"))) {
    cat("LOCFDR_UNAVAILABLE\n")
    quit(save = "no", status = 2)
  }
  suppressPackageStartupMessages(library(splines))
  source(file.path(src, "locfns.R"))
  source(file.path(src, "locfdr.R"))
  runner <- get("locfdr", envir = globalenv())
}
for (k in seq_len(n)) {
  z <- scan(file.path(indir, sprintf("z_%02d.txt", k - 1)), quiet = TRUE)
  r <- runner(z, plot = 0)
  delta <- as.numeric(r$fp0["mlest", "delta"])
  sigma <- as.numeric(r$fp0["mlest", "sigma"])
  p <- pnorm((z - delta) / sigma, lower.tail = FALSE)
  writeLines(c(sprintf("%.17g", delta), sprintf("%.17g", sigma)),
             file.path(indir, sprintf("fit_%02d.txt", k - 1)))
  writeLines(sprintf("%.17g", p), file.path(indir, sprintf("p_%02d.txt", k - 1)))
}
cat("LOCFDR_R_OK\n")
"""


@pytest.fixture(scope="session")
def r_reference(tmp_path_factory: pytest.TempPathFactory):
    """Run R's ``locfdr(z, plot = 0)`` once for all z-vectors.

    Returns ``(cases, results)`` where ``results[name]`` is a dict with the R
    ``delta``, ``sigma`` and per-gene upper-tail p-values.
    """
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript not found: R parity tests skipped")

    cases = _z_cases()
    workdir = tmp_path_factory.mktemp("locfdr_r_parity")
    for i, z in enumerate(cases.values()):
        np.savetxt(workdir / f"z_{i:02d}.txt", z, fmt="%.17g")

    script_path = workdir / "run_locfdr.R"
    script_path.write_text(_R_SCRIPT, encoding="utf-8")

    src = _locfdr_source_dir()
    rlib = _locfdr_rlib()
    cmd = [
        rscript,
        str(script_path),
        str(workdir),
        str(src) if src is not None else "",
        str(rlib) if rlib is not None else "",
        str(len(cases)),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=300, cwd=str(workdir)
    )
    if proc.returncode == 2 and "LOCFDR_UNAVAILABLE" in proc.stdout:
        pytest.skip(
            "locfdr is not installed and its R sources were not found "
            "(set LOCFDR_R_DIR or LOCFDR_RLIB)"
        )
    assert proc.returncode == 0, (
        f"Rscript failed ({proc.returncode})\nstdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr[-4000:]}"
    )
    assert "LOCFDR_R_OK" in proc.stdout

    results = {}
    for i, name in enumerate(cases):
        fit = np.loadtxt(workdir / f"fit_{i:02d}.txt")
        p = np.loadtxt(workdir / f"p_{i:02d}.txt")
        results[name] = {"delta": float(fit[0]), "sigma": float(fit[1]), "p": p}
    return cases, results


@pytest.mark.parametrize("name", _CASE_NAMES)
def test_locfdr_parity_with_r(name: str, r_reference) -> None:
    """Python delta/sigma/p-values match R's locfdr::locfdr(z, plot = 0)."""
    cases, reference = r_reference
    z = cases[name]
    ref = reference[name]
    assert math.isfinite(ref["delta"]) and math.isfinite(ref["sigma"])

    fit = fit_empirical_null(z, method="locfdr")
    p = empirical_null_pvalues(z, method="locfdr")

    assert fit["delta"] == pytest.approx(ref["delta"], rel=0, abs=_R_ATOL)
    assert fit["sigma"] == pytest.approx(ref["sigma"], rel=0, abs=_R_ATOL)
    assert p.shape == z.shape
    np.testing.assert_allclose(p, ref["p"], rtol=0, atol=_R_ATOL)


# ---------------------------------------------------------------------------
# Recovery / statistical sanity
# ---------------------------------------------------------------------------


def test_recovers_shifted_scaled_null() -> None:
    """z ~ N(1.5, 1.3^2) with a minority of large effects -> null recovered."""
    rng = np.random.default_rng(12345)
    z = np.r_[rng.normal(1.5, 1.3, 950), rng.normal(8.0, 1.0, 50)]

    fit = fit_empirical_null(z, method="locfdr")
    assert fit["method"] == "locfdr"
    assert math.isfinite(fit["delta"]) and math.isfinite(fit["sigma"])
    assert abs(fit["delta"] - 1.5) < 0.3
    assert abs(fit["sigma"] - 1.3) < 0.3

    p = empirical_null_pvalues(z, method="locfdr")
    assert np.all(np.isfinite(p))
    assert np.all((p >= 0.0) & (p <= 1.0))
    # The null bulk should stay mostly non-significant, the planted large
    # effects should be strongly significant under the empirical null.
    assert np.median(p[:950]) > 0.2
    assert np.median(p[950:]) < 1e-3


def test_pure_normal_null_is_close_to_theoretical() -> None:
    """With no alternatives the ML null should be close to N(0, 1)."""
    rng = np.random.default_rng(7)
    z = rng.normal(0, 1, 3000)
    fit = fit_empirical_null(z, method="locfdr")
    assert abs(fit["delta"]) < 0.3
    assert abs(fit["sigma"] - 1.0) < 0.3


def test_very_large_sample_locfdr_special_case() -> None:
    """N > 500000 triggers locfdr's default-interval / ``b = 1`` branch."""
    rng = np.random.default_rng(17)
    z = rng.normal(0, 1, 500_001)
    z[:200] += 4.0
    fit = fit_empirical_null(z, method="locfdr")
    assert math.isfinite(fit["delta"]) and math.isfinite(fit["sigma"])
    assert abs(fit["delta"]) < 0.1
    assert abs(fit["sigma"] - 1.0) < 0.1


# ---------------------------------------------------------------------------
# Robust fallback
# ---------------------------------------------------------------------------


def test_robust_method_matches_median_and_mad() -> None:
    rng = np.random.default_rng(3)
    z = np.r_[rng.normal(0, 1, 500), rng.normal(4, 1, 50)]
    fit = fit_empirical_null(z, method="robust")
    delta = float(np.median(z))
    sigma = 1.4826 * float(np.median(np.abs(z - delta)))
    assert fit["method"] == "robust"
    assert fit["delta"] == pytest.approx(delta, rel=0, abs=0.0)
    assert fit["sigma"] == pytest.approx(sigma, rel=0, abs=0.0)

    p = empirical_null_pvalues(z, method="robust")
    expected = special.ndtr(-(z - delta) / sigma)
    np.testing.assert_allclose(p, expected, rtol=0, atol=1e-15)


def test_locfdr_and_robust_agree_on_a_clean_normal_sample() -> None:
    rng = np.random.default_rng(11)
    z = rng.normal(0, 1, 2000)
    ml = fit_empirical_null(z, method="locfdr")
    ro = fit_empirical_null(z, method="robust")
    assert abs(ml["delta"] - ro["delta"]) < 0.3
    assert abs(ml["sigma"] - ro["sigma"]) < 0.3


def test_pvalues_follow_fitted_null() -> None:
    rng = np.random.default_rng(5)
    z = np.r_[rng.normal(0.5, 1.2, 800), rng.normal(5, 1, 200)]
    for method in ("locfdr", "robust"):
        fit = fit_empirical_null(z, method=method)
        p = empirical_null_pvalues(z, method=method)
        expected = special.ndtr(-(z - fit["delta"]) / fit["sigma"])
        np.testing.assert_allclose(p, expected, rtol=0, atol=1e-15)
        # Upper-tail p-values must be monotone decreasing in z.
        assert np.all(np.diff(p[np.argsort(z)]) <= 0.0)


# ---------------------------------------------------------------------------
# Error cases / degenerate inputs / determinism
# ---------------------------------------------------------------------------


def test_unknown_method_raises() -> None:
    z = np.array([0.1, -0.2, 0.3, 0.0, 1.0])
    with pytest.raises(ValueError, match="unknown empirical-null method"):
        fit_empirical_null(z, method="chi-square")
    with pytest.raises(ValueError, match="unknown empirical-null method"):
        empirical_null_pvalues(z, method="bogus")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_raises(bad: float) -> None:
    z = np.array([0.1, bad, 0.3, 0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        fit_empirical_null(z)
    with pytest.raises(ValueError, match="finite"):
        empirical_null_pvalues(z, method="robust")


def test_degenerate_data_returns_nan() -> None:
    cases = {
        "empty": np.array([]),
        "too_few": np.array([0.1, -0.2, 0.3]),
        "all_equal": np.full(100, 0.5),
    }
    for name, z in cases.items():
        fit = fit_empirical_null(z, method="locfdr")
        assert np.isnan(fit["delta"]), name
        assert np.isnan(fit["sigma"]), name
        assert fit["method"] == "locfdr"
        p = empirical_null_pvalues(z, method="locfdr")
        assert p.shape == z.shape, name
        assert np.all(np.isnan(p)), name

    # The robust fallback also reports NaN when it cannot scale the null.
    for z in (np.array([]), np.array([0.5]), np.full(100, 0.5)):
        fit = fit_empirical_null(z, method="robust")
        assert np.isnan(fit["delta"]) and np.isnan(fit["sigma"])
        assert np.all(np.isnan(empirical_null_pvalues(z, method="robust")))


def test_determinism() -> None:
    rng = np.random.default_rng(99)
    z = np.r_[rng.normal(0, 1, 600), rng.normal(3, 1, 80)]
    first = fit_empirical_null(z)
    second = fit_empirical_null(z.copy())
    assert first == second
    p1 = empirical_null_pvalues(z)
    p2 = empirical_null_pvalues(z.copy())
    np.testing.assert_array_equal(p1, p2)
    assert np.array_equal(p1, empirical_null_pvalues(list(z)))


def test_accepts_list_input_and_preserves_shape() -> None:
    z = [0.5, -0.3, 1.2, -1.1, 0.0]
    fit = fit_empirical_null(z, method="robust")
    ref = fit_empirical_null(np.asarray(z), method="robust")
    assert fit == ref
    p = empirical_null_pvalues(z, method="robust")
    assert p.shape == (len(z),)
    assert math.isfinite(fit["delta"]) and math.isfinite(fit["sigma"])
