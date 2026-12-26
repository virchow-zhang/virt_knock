# Changelog

All notable changes to `virt_knock`. This project follows the scTenifoldKnk
algorithm.

## 0.6.3 — R integer-seed parity, 20k-gene V100 capacity, and validation hardening

### Added

- **Independent R >= 3.6 RNG stream (`rng_mode="r"`, default)**: `RStream` in
  `virt_knock/_rng.py` ports R's `MT19937` seeding, `R_unif_index` rejection
  sampling for cell bootstraps, and two-uniform Inversion normal variates for
  CP-ALS factor initialization (`rng_mode="numpy"` retains historical NumPy
  streams).
- **Optional R spectral alignment (`r_numerics=True`, `--r-numerics`)**:
  delegates final heat-kernel or RSpectra directed manifold eigensolves to
  `Rscript` when round-off-level numerical parity checks against R are needed.
- **20,000-gene FP64 capacity optimizations on a 16 GB V100**:
  - lossless CSR packing (`_pack_network`) for large exact PC networks, now
    also preserved when `prior_network` is provided via sparse `PriorEdges`;
  - adaptive dense / CSR / streamed slice storage in `tensor_decompose_cp`;
  - cell-side dual Gram evaluation (`_dual_direction`) for `knockout_direction`
    when cells are fewer than genes;
  - matrix-free ARPACK + CUDA `matvec` partial eigensolver
    (`_partial_alignment`) for large directed manifold alignments (`n >= 4096`),
    with residual verification and Krylov subspace retry;
  - isolated zero row/column pruning and tiled reconstruction in `_network_heat`.
- **CLI & batch flags**: `--td-max-error`, `--no-outlier-filter`,
  `--min-exp-avg`, `--min-exp-sum` in `virt_knock`; `--empirical-null` and
  `--strict-lambda` in `examples/batch_tf_knockout.py`; GitHub Actions CI.

### Fixed

- Directed manifold alignment now uses `torch.linalg.eig` (selecting modes by
  smallest positive real part after canonical label ordering) unless the joint
  Laplacian is strictly symmetric, and `_dense_alignment` raises `RuntimeError`
  when fewer than `d` valid modes exist.
- Unified GPU and CPU input validation in `hk_manifold_alignment` and
  `knockout_direction` (invalid diffusion time `t`, non-finite `wt_network`,
  mismatched tensor `H` dimensions, and zero/non-finite cell library sizes
  under `regress_lib_size=True`).
- `build_pc_networks(..., method="randomized")` now accepts `random_state=None`
  and `np.random.Generator` without crashing and uses a local `torch.Generator`
  instead of mutating global PyTorch RNG state.
- `tensor_decompose_mean` accumulates in place and supports sparse CSR networks
  without allocating a 3-D stacked copy in host memory.
- `pc_network_exact` no longer repeats CPU standardization or dense `G × G`
  `build_prior_matrix` allocations when running on CUDA.
- `scTenifoldKnkCUDA` fails fast on duplicate gene names in `data.index`,
  out-of-range R integer seeds, and empty post-QC matrices.
- `examples/batch_tf_knockout.py` hashes all WT-affecting parameters and
  post-QC gene/cell labels in the WT cache filename, uses embedding-scale
  `noise_levels` in `--ma-method manifold` mode (avoiding false positives on
  zero-outdegree TFs), and enables `_packed` sparse networks on CUDA.
- Removed import-time process-global `warnings.filterwarnings("ignore",
  category=RuntimeWarning)` side-effect from `virt_knock.core`.
- Sanitized gene symbols containing path separators in CLI/example filenames
  and standardized differential-regulation CSV exports (`index=False`).

## 0.6.2 — device-tensor API (no heat-kernel round trip)

### Added

- `heat_kernel(..., return_tensor=True)` returns the float64 heat kernel as a
  torch tensor on the selected device instead of copying it to the host.
- `kernel_effect(..., return_tensor=True)` accepts a torch heat kernel (in the
  `stats["genes"]` order) and returns a device tensor; the NumPy/DataFrame
  routes are unchanged.
- `hk_manifold_alignment(..., return_tensor=False)` accepts `H` as a torch
  tensor (or computes it on the device when `H=None`) and keeps the log-CPM
  stats, kernel effect and distance matrix entirely in float64 on the GPU; the
  final table is only copied back when `return_tensor=False`.
- `benchmark/bench_v100.py` now keeps the synthetic/real heat kernel on the
  device when running on CUDA.

### Measured (real GSE120064, 7,627 genes)

| stage | 0.6.1 | 0.6.2 |
|:--|--:|--:|
| heat kernel (numpy output) | 3.8 s | **2.1 s** (device tensor) |
| hk alignment, all 7,627 knockouts | 1.57 s | **1.21 s** (H on device) |

Values are identical (`max |diff| = 0` in the parity test).

## 0.6.1 — vectorised log-CPM / kernel effect; the whole direction kernel on the GPU

### Changed

- **`log_cpm` vectorised and copy-lean**: only the requested gene rows are
  converted to float64 (the full counts matrix is no longer densified), the
  log1p(CPM) transform is done in place, and the per-gene standard deviations
  are accumulated in row blocks instead of a second full-size temporary.
  New `return_L=False` option lets callers that only need ``mu``/``sd``
  (e.g. `hk_manifold_alignment`) avoid retaining the large matrix.
- **`kernel_effect` / knock-out assignment vectorised**: the per-gene distance
  overwrite is done with a mask/values pair instead of nested Python indexing,
  and the effect loop only touches the genes of each knockout set, keeping an
  all-gene screen at O(n_genes²) rather than O(n_genes³).
- **The entire direction kernel now runs on the GPU**: log1p(CPM), optional
  library-size regression, Pearson correlation, heat kernel and kernel effect
  all stay in torch.float64 on the device; only the final score matrix is
  copied back (NumPy fallback if CUDA is unavailable). This removes the
  correlation-matrix round trip that previously dominated `knockout_direction`.

### Measured on the real GSE120064 matrix (7,627 genes × 10,741 cells, 10 nets)

| stage | 0.5.0 | 0.6.0 | 0.6.1 |
|:--|--:|--:|--:|
| PC exact (10 nets) | 33.2 s | 7.5 s | 4.3 s |
| heat-kernel alignment, all knockouts | 2.2–3.4 s | 3.4 s | 2.0 s |
| direction kernel, all knockouts | 9.1 s | 6.5 s | 3.1 s |

(PC exact varies with host CPU load; the 0.6.1 run was on a quieter host.)

## 0.6.0 — GPU pcNet/direction, locfdr null, prior networks, memory check

### Added

- **Prior gene regulatory networks** (`prior_network`, `--prior-network`,
  batch `--prior-network`): two-column regulators/targets tables whose edges
  keep their regression weight through the quantile filter, with duplicate
  edges weighted by multiplicity and unknown genes ignored, exactly as
  `pcNet(priorNetwork=...)` in scTenifoldNet 1.4.3. Supported by both the
  exact and randomized PC solvers; new `virt_knock/prior.py`.
- **Memory check** (`check_memory`, `--no-memory-check`): port of
  `scTenifoldNet::checkMemory` (same calibrated model and warning) called
  after QC in the pipeline; new `virt_knock/memory.py`.
- **Faithful locfdr empirical null** (`empirical.py`, `fit_empirical_null`,
  `empirical_null_pvalues`): exact port of locfdr 1.1-8's `locmle` and the
  `mlest` two-stage routine used by `scTenifoldKnk(dr_empiricalNull = TRUE)`.
  Python-vs-R difference: delta 6.7e-16, sigma 3.3e-16, p-values 2.8e-16.
  `--empirical-null` now uses this MLE (the previous median/MAD version is
  still available as `empirical_null="robust"`); degenerate fits fall back to
  the theoretical chi-square null, as R's `try()` does.

### Changed

- **Exact pcNet now runs on the GPU**: the secular-equation solve, the
  ``WᵀZ`` coefficient product and the type-7 quantile filter all use
  torch.float64 on CUDA (NumPy fallback, and automatic fallback if a CUDA
  operation fails). Parity with the NumPy/R path is ~5e-15. Measured on the
  real 7,627-gene TAC matrix: 10 networks in 7.5 s (0.75 s/net) instead of
  33.2 s (3.3 s/net); isolated per-network time is ~0.36 s.
- **Direction kernel and heat-kernel reconstruction on the GPU**: the
  gene-gene Pearson correlation matrix is computed with chunked
  torch.float64 on CUDA (correlation stage 5.3 s → 0.78 s, 6.8×), and
  `heat_kernel` now reconstructs `V diag(w) Vᵀ` on the device instead of
  moving the eigenvectors back for a CPU matmul (7,627² heat kernel
  4.6 s → 2.6 s). The full direction kernel on the real matrix: 9.1 s → 6.5 s.
- CP tensor decomposition remains randomly initialised (as in R's rTensor);
  it is deterministic for a given `random_state` but cannot be bit-identical
  to R — this is inherent to CP-ALS, not an implementation gap.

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
  CPM on, direction on, `max_mt_ratio=0.1`, `q=0.9`.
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
