# Changelog

All notable changes to `virt_knock`. This project follows the scTenifoldKnk
algorithm; version 0.4.0 tracks scTenifoldKnk 2.0.0.

## 0.4.0 — scTenifoldKnk 2.0 workflow

### Added

- **Heat-kernel manifold alignment** (`heat_kernel`, `hk_manifold_alignment`,
  `ma_method="heat"`, `--ma-method heat`, `--heat-t`). The heat kernel of the
  WT network is computed once and every knockout is read from it, so a
  transcriptome-wide screen no longer pays one manifold alignment per gene.
- **Predicted direction of the response** (`knockout_direction`): `direction`
  and `directionScore` columns in the differential-regulation table, and
  `perturbationDirections` (±1/0) in transcriptome-wide mode. CLI:
  `--direction` / `--no-direction`, `--direction-t`, `--regress-lib-size`.
- **Transcriptome-wide mode** (`scTenifoldKnkCUDA.run_transcriptome_wide`,
  `TranscriptomeWideResult`, `--transcriptome-wide`), including subsets via
  `-g`.
- **Perturbation map** (`perturbation_map`, `--signature FILE`) with
  `signature` and `pca` layouts, cosine similarity to a reference signature,
  ranking, highlighting and PNG export (new `[plot]` extra).
- **CPM normalization** (`cpm_normalize`) after QC, matching
  `scTenifoldNet::cpmNormalization`; `--no-cpm` restores the old behaviour.
- `differential_regulation_from_distances` for the heat-kernel route.
- Optional empirical null (`--empirical-null`), a robust median/MAD
  approximation of `locfdr`.
- `scripts/validate_vs_r.py`: direct numerical comparison with the
  scTenifoldKnk 2.0 R sources (heat kernel, hk alignment, direction,
  dRegulation, perturbationMap).
- Test suite (`tests/`): core pipeline, heat-kernel features, perturbation
  map, including R-parity tests that skip when R is unavailable.

### Changed

- **CPM normalization is on by default.** This changes numerical results
  compared with 0.3.x and brings the pipeline in line with the R package.
  Pass `--no-cpm` / `cpm=False` for pre-normalized input or to reproduce
  0.3.x runs.
- **Box-Cox statistics now port `MASS::boxcox` exactly** (geometric-mean
  scaling, Taylor series near λ = 0, 1000-point grid, raw power transform).
  Z-scores and rankings can differ slightly from 0.3.x; they now match R.
- **Differential-regulation tables gained `direction` and `directionScore`
  columns** (scTenifoldKnk 2.0 behaviour). Disable with `--no-direction`.
- Default `ma_method` is resolved per mode: manifold for single/multi-gene
  knockouts, heat for transcriptome-wide.
- Version 0.4.0 in `__init__` and `pyproject.toml` (they previously
  disagreed: 0.3.0 vs 0.2.0).

### Fixed

- Distances at floating-point noise level no longer produce significant
  p-values (scTenifoldKnk ≥ 1.1.4 rule).
- `README` no longer claims that the bootstrap mean is equivalent to the CP
  tensor reconstruction; the approximation is now documented explicitly.
- `examples/batch_tf_knockout.py` now uses the shared WT network and one heat
  kernel for all TF knockouts (previous version ran one manifold alignment per
  TF), applies CPM normalization, and stores direction columns.
- `.gitignore` no longer hides `tests/test_*.py`.

### Known differences from scTenifoldKnk 2.0.0

- Tensor decomposition is the bootstrap mean, not a rank-`td_K` CP
  decomposition.
- PC networks use a randomized low-rank SVD, not the exact per-gene PCR of
  `scTenifoldNet`; per-subsample gene dropping, prior networks and the
  mitochondrial-read filter (`maxMTratio`) are not implemented.
- The empirical null is a robust approximation of `locfdr::locfdr`.
- The PCA layout of `perturbation_map` can differ from R by an overall sign of
  the axes (singular-vector sign is arbitrary).

## 0.3.0 — species-aware enrichment

- Species-aware enrichment library selection (`--species`), tqdm progress
  bars, timestamped outputs, OMP fix, `--no-bootstrap` fix.

## 0.2.0 and earlier

- Initial CUDA-native implementation of scTenifoldKnk (QC, PC networks,
  tensor mean, manifold alignment, differential regulation) with optional
  GSEA/ORA enrichment.
