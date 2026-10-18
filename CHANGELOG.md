# Changelog

All notable changes to `virt_knock`. This project follows the scTenifoldKnk
algorithm; version 0.5.0 completes the scTenifoldKnk 2.0 pipeline.

## 0.5.0 — exact upstream pipeline (PC networks + CP tensor decomposition)

### Added

- **Exact PC networks** (`pc_network_exact`, `--pc-method exact`): line-for-line
  port of `scTenifoldNet::pcNet` 1.4.3 (Gram eigendecomposition + vectorized
  secular-equation rank-one downdates, float64). Matches the R source to
  ~2e-15 in `scripts/validate_vs_r.py`. Now the default; `--pc-method
  randomized` keeps the 0.4 randomized-SVD route.
- **CP tensor decomposition** (`tensor_decompose_cp`, `--td-method cp`,
  `--td-k`, `--td-max-iter`, `--td-n-decimal`): deterministic CP-ALS matching
  the scTenifoldKnk denoising step (rank 3, max_iter 1000, tol 1e-5,
  reconstruction averaged over networks, max-abs scaling, 3-decimal rounding).
  Now the default; `--td-method mean` restores the 0.4 bootstrap mean.
- **Mitochondrial-ratio QC** (`run_qc(max_mt_ratio=0.1)`,
  `--max-mt-ratio`): matches `scTenifoldNet::scQC` (cells with > 10% of reads
  from `MT-` genes are removed; negative value disables the filter).
- **Benchmark script** `benchmark/bench_v100.py` (CPU/GPU; PC exact vs
  randomized, CP, heat kernel, heat-kernel alignment for all knockouts,
  direction kernel, optional full pipeline; JSON + Markdown output).

### Fixed

- Duplicate `-g` genes are de-duplicated (`gKO <- unique(gKO)` in R); they no
  longer double the knockout effect.
- Randomized PC network edge filtering used the pre-scaling threshold; the
  quantile filter is now applied after max-abs scaling, and `q=0/1` disables
  filtering as in R.
- `differential_regulation()` / `differential_regulation_from_distances()`:
  a string `ko_genes` is treated as one gene, unknown genes raise an error,
  and `ko_genes=None` excludes no gene (R's `gKO = NULL`); the legacy
  `n_ko_genes` rank-based fallback is now opt-in only.
- Transcriptome-wide mode with `-g` where every requested gene is missing now
  errors instead of silently running the whole transcriptome.
- R's "knocked-out gene has no outgoing edges" numerical-noise warning is
  emitted.
- Constant-distance Box-Cox/Z follows R's degenerate path (`nD = d²`, `Z = NaN`);
  `cal_fdr` leaves NA p-values as NA.
- The manifold-alignment route now uses float64 (was float32).
- `--signature` is validated before the run (needs `--direction` and at least
  3 target genes, as R's `perturbationMap` requires).
- Batch example defaults to `--transpose never` (genes × cells) and includes
  the network/tensor settings in the WT cache name.

### Changed

- Defaults now match the R pipeline: `pc_method="exact"`, `td_method="cp"`,
  CPM on, direction on, `max_mt_ratio=0.1`, `q=0.95` (R's
  `scTenifoldKnk` default is 0.9; pass `--q 0.9` for that).
- `--all-cells` documentation fixed: it disables cell subsampling but keeps
  `-n` networks.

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

### Known differences from scTenifoldKnk 2.0.0 at 0.4.0

- Tensor decomposition was the bootstrap mean (0.5.0: CP is the default).
- PC networks used randomized SVD (0.5.0: exact `pcNet` is the default);
  prior networks and `checkMemory` are still not implemented.
- The mitochondrial-read filter was missing (0.5.0: `max_mt_ratio`).
- The empirical null is a robust approximation of `locfdr::locfdr` (unchanged).
- The PCA layout of `perturbation_map` can differ from R by an overall sign of
  the axes (singular-vector sign is arbitrary; unchanged).

## 0.3.0 — species-aware enrichment

- Species-aware enrichment library selection (`--species`), tqdm progress
  bars, timestamped outputs, OMP fix, `--no-bootstrap` fix.

## 0.2.0 and earlier

- Initial CUDA-native implementation of scTenifoldKnk (QC, PC networks,
  tensor mean, manifold alignment, differential regulation) with optional
  GSEA/ORA enrichment.
