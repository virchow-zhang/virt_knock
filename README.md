# virt_knock — CUDA-Native Single-Cell Virtual Gene Knockout

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

GPU-accelerated implementation of the **scTenifoldKnk** algorithm (Osorio et al., *Patterns*, 2022) for predicting gene function via single-cell gene regulatory network perturbation.

> **v0.6.3 — R integer-seed parity, 20k-gene 16 GB V100 FP64 optimizations, and validation hardening**:
> integer seeds now reproduce R's `MT19937` / `R_unif_index` / Inversion `rnorm` streams independently (`--rng-mode numpy` preserves legacy streams; `--r-numerics` optionally delegates final spectral solves to `Rscript`), 20,000-gene FP64 runs fit on a single 16 GB V100 via lossless CSR network packing, cell-side dual Gram direction evaluation, and matrix-free ARPACK directed alignment, and sparse prior-network filtering / GPU-CPU input validation / batch WT cache fingerprinting are hardened. See [SEEDS.md](SEEDS.md), [V100.md](V100.md), and [AUDIT.md](AUDIT.md).

---

## What is new in 0.6.3 (R seed parity, 20k V100 capacity, and hardening)

- **Independent R >= 3.6 integer-seed stream (`rng_mode="r"`, default)**: bootstrap cell sampling and CP-ALS normal factor initialization match R's default RNG streams without calling R; `--r-numerics` optionally runs the final spectral alignment in `Rscript` (`RSpectra` for manifold) when bit-close round-off comparison is required.
- **20,000-gene FP64 capacity on a 16 GB V100**: lossless CSR network packing (`_pack_network`, including sparse prior-edge restoration), adaptive dense / CSR / streamed CP-ALS storage, cell-side dual Gram direction kernel (`_dual_direction`), and matrix-free ARPACK + CUDA `matvec` directed manifold alignment (`_partial_alignment`).
- **Validation & batch-pipeline hardening**: unified GPU/CPU validation for `hk_manifold_alignment` and `knockout_direction(..., regress_lib_size=True)`, memory-lean CSR-compatible `tensor_decompose_mean`, sparse `PriorEdges` caching (eliminating repeated dense `G × G` prior allocations), full parameter/gene-set fingerprinting for `examples/batch_tf_knockout.py` WT caches, per-knockout embedding-scale manifold noise thresholds, and removal of import-time global `RuntimeWarning` suppression.

## What is new in 0.6.2 (device-tensor API)

- **`heat_kernel(..., return_tensor=True)`** returns a float64 torch tensor on the device instead of a NumPy copy.
- **`hk_manifold_alignment(..., H=<tensor>, return_tensor=True)`** accepts a device heat kernel (or computes one on the device when `H=None`) and keeps the log-CPM stats, kernel effect and distance matrix on the GPU; only the final table is copied back when `return_tensor=False`.
- **`kernel_effect(..., return_tensor=True)`** consumes/returns device tensors (heat kernel in `stats["genes"]` order).
- Real 7,627-gene matrix: heat kernel 3.8 s → **2.1–2.3 s** (no D2H); hk alignment for all knockouts 1.57 s → **1.2–1.8 s**. Values are identical (`max |diff| = 0` in the parity tests).

## What is new in 0.6.1 (last CPU hotspots removed)

- **Vectorised, copy-lean `log_cpm`**: only the requested gene rows are densified, the log1p(CPM) transform is in place, standard deviations are accumulated in blocks, and `return_L=False` avoids retaining the large matrix for callers that only need `mu`/`sd`.
- **Vectorised kernel effect and knock-out overwrite**: the per-gene distance assignment uses a mask/values pair, and the effect loop only touches each knockout's genes (O(n_genes²) for all-gene screens, not O(n_genes³)).
- **The entire direction kernel now runs on the GPU**: 8,000 genes 9.6 s (0.6.0) → **3.9 s**; 7,627-gene real matrix 6.5 s → **3.1 s**. `hk_manifold_alignment` for all 7,627 knockouts: 3.4 s → **2.0 s**.
- Version 0.6.1; no API changes.

## What is new in 0.6.0 (GPU pcNet, locfdr null, prior networks, memory check)

- **Exact `pcNet` on the GPU.** The secular-equation solve, the `WᵀZ` coefficient product and the type-7 quantile filter run in torch.float64 on CUDA (NumPy fallback, automatic fallback on any CUDA failure). One network at 7,627 genes × 500 cells: ~0.36 s; parity with the NumPy/R path ~5e-15.
- **Faithful `locfdr` empirical null.** `empirical.py` ports `locfdr` 1.1-8's `locmle` and the `mlest` two-stage routine used by `scTenifoldKnk(dr_empiricalNull = TRUE)`; Python-vs-R differences are delta 6.7e-16, sigma 3.3e-16, p 2.8e-16. `--empirical-null` uses it (`empirical_null="robust"` keeps the median/MAD version).
- **Prior gene regulatory networks** (`--prior-network`, regulators/targets): prior edges keep their weight through the quantile filter, duplicates are weighted by multiplicity, unknown genes are ignored — matching `pcNet(priorNetwork=...)` 1.4.3, with both PC solvers and the batch script.
- **Memory estimate** (`check_memory`, `--no-memory-check`): port of `scTenifoldNet::checkMemory`'s calibrated model; the pipeline warns after QC when the estimated tensor memory exceeds the available host memory.
- **Heat-kernel reconstruction and direction correlation on the GPU** (0.6.0 baseline; 0.6.1 extends it to the whole direction chain).
- Integer seeds now initialize a fresh local R-compatible stream for CP, separate from cell sampling.
- **Benchmark script** for CPU/GPU: `benchmark/bench_v100.py`.

## What is new in 0.5.0 (exact upstream pipeline)

- **Exact PC networks by default.** `pc_network_exact()` ports `scTenifoldNet::pcNet` 1.4.3 line-for-line: Gram eigendecomposition + secular-equation rank-one downdates, float64, matching R to ~2e-15 in the validation script. `--pc-method randomized` keeps the fast 0.4 approximation. On CPU the exact solver is often *faster* than the old randomized one as well.
- **CP tensor decomposition by default.** `tensor_decompose_cp()` implements the CP-ALS denoising of scTenifoldKnk (`td_k=3`, `td_max_iter=1000`, `td_max_error=1e-5`, `td_n_decimal=3` rounding). `--td-method mean` restores the bootstrap mean of 0.4.
- **Mitochondrial-ratio QC** (`max_mt_ratio=0.1`, as in `scTenifoldNet::scQC`), exposed as `--max-mt-ratio` (negative disables).
- **Fixed**: duplicate `-g` genes no longer double the knockout effect (R does `gKO <- unique(gKO)`); the randomized-SVD edge filter was applied before scaling (wrong threshold) and is now fixed; `differential_regulation()` validates `ko_genes` like R (strings, unknown genes, no silent rank-based exclusion); missing `-g` genes in transcriptome-wide mode can no longer silently run the whole transcriptome; R's "no outgoing edges" warning is emitted; `q=0/1` disables edge filtering as in R; constant-distance Box-Cox/Z follows R's degenerate path; the manifold route is float64.
- **Benchmark script** for CPU/GPU: `benchmark/bench_v100.py`.

## What is new in 0.4.0 (scTenifoldKnk 2.0 features)

| scTenifoldKnk 2.0 feature | virt_knock implementation | CLI |
|:--|:--|:--|
| Direction of each gene's response (`knockoutDirection`) | `knockout_direction()`; `direction` / `directionScore` columns of the differential-regulation table | `--direction` (default), `--direction-t`, `--regress-lib-size` |
| Heat manifold alignment: all knockouts from one heat kernel of the WT network (`heatKernel`, `hkManifoldAlignment`) | `heat_kernel()`, `hk_manifold_alignment()`; `ma_method="heat"` | `--ma-method heat`, `--heat-t` |
| Transcriptome-wide perturbation (`transcriptomeWide`) | `scTenifoldKnkCUDA.run_transcriptome_wide()`, `TranscriptomeWideResult` | `--transcriptome-wide` |
| Perturbation map against a signature (`perturbationMap`) | `perturbation_map()` with `signature` and `pca` layouts | `--signature FILE` |

0.4 also aligned the pre-existing statistics with scTenifoldKnk:

- **CPM normalization** after QC (`cpm_normalize`). Use `--no-cpm` when the input is already normalized.
- **Box-Cox statistics now follow `MASS::boxcox`** (geometric-mean scaling, Taylor series near λ = 0, same 1000-point grid), so Z-scores match the R package.
- **Floating-point noise rule** (scTenifoldKnk ≥ 1.1.4): distances at the level of floating-point noise get p = 1 instead of being ranked as hits.
- **Knocked-out genes are excluded** from the FC expectation by identity.
- Optional **empirical null** (`--empirical-null`); 0.6.0 replaces the 0.4 median/MAD approximation with a faithful `locfdr` MLE port.

---

## How It Works

```
Expression matrix          PC networks (bootstrap)        WT / KO comparison        Differential regulation        Enrichment
(genes × cells)    ──►     (GPU exact pcNet FP64)  ──►    manifold alignment   ──►  Box-Cox Z + chi-square   ──►  GSEA + ORA
        │                          │                       or heat kernel             + FDR + direction
        ▼                          ▼                              │
   QC + CPM                tensor decomposition                  ├──► direction kernel (knockoutDirection)
                                (CP-ALS FP64)                     └──► transcriptome-wide: one kernel, all knockouts
                                                                          └──► perturbation_map vs signature
```

The algorithm builds multiple gene regulatory networks from bootstrapped cell subsets, denoises and averages them into a WT tensor via CP decomposition, simulates a knockout by zeroing the target gene's outgoing edges, then measures the response of every gene — either by non-linear manifold alignment of the WT/KO networks or, in 2.0 style, from the heat kernel of the WT network.

## Performance on a Tesla V100

Measured with `benchmark/bench_v100.py` on a **Tesla V100-SXM2-16GB** (PyTorch 2.6.0+cu118, CUDA 11.8, Windows; synthetic 5-module counts, 20,000 cells, 10 bootstrap networks × 500 cells, q=0.9, n_comp=3, td_k=3). Full JSON/Markdown results: [`benchmark/results_v100.json`](benchmark/results_v100.json), [`benchmark/results_v100.md`](benchmark/results_v100.md).

| genes | PC exact (10 nets) | PC randomized | CP | heat kernel | hk all KOs | direction kernel |
|--:|--:|--:|--:|--:|--:|--:|
| 1,000 | 1.4 s | 11.1 s | 53 ms | 21 ms | 0.19 s | 0.17 s |
| 3,000 | 1.6 s | 32.6 s | 0.31 s | 0.22 s | 0.62 s | 0.65 s |
| 5,000 | 3.2 s | 60.9 s | 1.1 s | 0.77 s | 1.4 s | 1.8 s |
| 8,000 | 4.3 s | 1.7 min | 2.3 s | 2.4 s | 2.2 s | 3.8 s |

- **Dense matmul core** (832 × 42,507 @ 42,507 × 7,901, float32): **14.0 TFLOPS**, 40 ms/op.
- **Exact PC solver on the GPU**: the secular solve, coefficient product and quantile filter run in torch.float64 on CUDA; per network 0.36 s at 7,627 genes. It is ~19× faster than the old randomized approximation at 5,000 genes and far more faithful to R (on real data their networks correlate only 0.60).
- **Direction kernel entirely on the GPU** (0.6.1): log1p(CPM), optional library-size regression, correlation, heat kernel and kernel effect stay in float64 on device; only the score matrix is copied back. 8,000 genes: 9.6 s (0.6.0) → **3.8 s**.
- **Heat kernel stays on the device** (0.6.2, `return_tensor=True`): 8,000-gene kernel 2.4 s, and all 8,000 knockouts 2.2 s (was 4.0 s when the kernel was copied back and consumed on the CPU).
- **Heat-kernel route**: one `eigh` + one product gives the perturbation distances of *every* gene as a knockout — 1.4 s for all 5,000 knockouts at 5,000 genes.
- **End to end** (1,000 genes, 10 networks): single knockout 1.9 s (manifold) / 1.9 s (heat); transcriptome-wide 100 knockouts 1.8 s (network construction included each run; reuse `prepare()` to avoid rebuilding).

### Real-data benchmark (mouse TAC scRNA-seq)

`GSE120064` TAC raw UMI matrix (36,950 genes × 11,492 cells); after `run_qc` (library size, outlier, detection-rate filters) **7,627 genes × 10,741 cells** remain. The matrix was copied read-only into `_realdata/` for the run (the original file was not modified). Ten bootstrap networks of 500 cells, q=0.9, td_k=3:

| stage | time |
|:--|--:|
| QC + CPM | 6.3 s |
| PC exact (10 nets) | 4.3 s (0.43 s/net) |
| PC randomized (10 nets) | 93.5 s (9.3 s/net) |
| CP tensor (fit 0.31, 8 iterations) | 2.1 s |
| heat kernel (7,627², kept on device) | 2.3 s |
| heat-kernel manifold alignment, all 7,627 knockouts | 1.8 s |
| direction kernel, all 7,627 knockouts | 3.2 s |

**The exact and randomized PC networks correlate only 0.60 on this real matrix** (0.93 on synthetic data): the old randomized approximation can materially change the network, which is why exact `pcNet` is the default now. Results: [`benchmark/results_v100_real_cardio_optimized.md`](benchmark/results_v100_real_cardio_optimized.md) / [`.json`](benchmark/results_v100_real_cardio_optimized.json).

> **Note on this dataset:** its median mitochondrial-read fraction is ~55%, so the default `max_mt_ratio=0.1` QC keeps only 305 of 11,492 cells. The benchmark disables that filter (`max_mt_ratio=None`) to keep 10,741 cells; when running this matrix through the CLI, pass `--max-mt-ratio -1` (or a higher threshold) to match the pre-0.5 cell counts.

Reproduce:

```bash
python benchmark/bench_v100.py --device cuda \
    --genes 1000 3000 5000 --cells 20000 --n-nets 10 --n-samp-cells 500 \
    --output benchmark/results_v100
```

> The measurement machine had a CUDA 11.4-era driver (472.50), so a CUDA 11.8 PyTorch build was used. For newer drivers, the regular `cu126` wheels work unchanged.

## Installation

```bash
python -m pip install .
# Or directly from GitHub:
# python -m pip install "git+https://github.com/virchow-zhang/virt_knock.git"
# Optional extras (enrichment & plotting):
python -m pip install ".[enrich,plot]"
```

Set `VIRT_KNOCK_DEVICE=cpu` or `VIRT_KNOCK_DEVICE=cuda` before importing
the package. The default is automatic selection. An explicit unavailable
device raises an error. Existing per-function CUDA fallbacks may still
run individual operations on the CPU.

## Quick Start

### CLI

```bash
# Single knockout with predicted direction (default)
virt_knock -i expression.tsv -g ETS1

# Heat manifold alignment for one knockout
virt_knock -i expression.tsv -g ETS1 --ma-method heat --heat-t 10

# Use all cells with multi-network averaging (recommended for robust results)
virt_knock -i expression.tsv -g ETS1 --no-bootstrap -n 10

# Multi-gene knockout (genes knocked out together)
virt_knock -i expression.tsv -g ETS1,FOXP3 -n 10 -c 500

# Keep edges from a prior regulatory network through the q filter
virt_knock -i expression.tsv -g ETS1 --prior-network prior_edges.tsv

# Transcriptome-wide: knock out every gene of the network, read from one heat kernel
virt_knock -i expression.tsv --transcriptome-wide

# Transcriptome-wide for selected genes, ranked against a disease-vs-control signature
# (>=3 target genes: perturbation_map needs at least 3 knockout profiles)
virt_knock -i expression.tsv --transcriptome-wide -g ETS1,FOXP3,GATA3 \
    --signature disease_vs_control.tsv

# Mouse enrichment, input already normalized
virt_knock -i expression.tsv -g Ets1 --no-cpm --enrich --species mouse

# Custom output directory (timestamped by default)
virt_knock -i expression.tsv -g ETS1 -o ./results
```

> **Note**: output directories are timestamped by default (e.g. `output/ETS1_n10_20260607_120000/`). Use `--no-timestamp` to disable.
>
> **CPM normalization** is applied after QC by default, as in the R package. Pass `--no-cpm` if the matrix is already normalized.
>
> **Subsampling warning**: when `-c ≤ 500`, the KO gene may not rank first due to insufficient signal. Consider `--all-cells` or `--no-bootstrap -n 10` for biologically robust results.

### Python API

```python
import pandas as pd
from virt_knock import scTenifoldKnkCUDA

# Load raw counts (genes × cells)
data = pd.read_csv("expression.tsv", sep="\t", index_col=0)

# Single knockout: manifold alignment + direction (scTenifoldKnk 2.0 defaults)
sc = scTenifoldKnkCUDA(
    data=data,
    ko_genes=["Ets1"],
    n_nets=10,          # bootstrap networks
    n_samp_cells=500,   # cells per subsample
    n_comp=3,           # PC components
    q=0.95,             # edge pruning quantile
)
result = sc.run()

print(result.head(20))
#         Gene  Distance  boxcox_transformed_distance      Z        FC  p-value  adjusted_p-value direction  directionScore
# 0       Ets1  0.000146                      ...          ...     ...     ...          ...          down              NaN
# 1       Flt1  0.000003                      ...          ...     ...     ...          ...          down              -1.23
# ...

# Save results
result.to_csv("knockout_results.csv")
```

Heat-kernel route for a single knockout (no manifold alignment):

```python
sc = scTenifoldKnkCUDA(data, ko_genes=["Ets1"], ma_method="heat", ma_heat_t=10)
result = sc.run()
```

Transcriptome-wide perturbation and perturbation map:

```python
sc = scTenifoldKnkCUDA(
    data=data,
    transcriptome_wide=True,   # default ma_method="heat"
    n_nets=10,
    n_samp_cells=500,
)
tw = sc.run_transcriptome_wide()          # every gene; or target_genes=["ETS1", "FOXP3"]

tw.distances                            # knockouts × genes (perturbationDistances)
tw.directions                           # knockouts × genes (+1 up, -1 down, 0 unknown)

# Rank knockouts against a disease-vs-control signature (named pandas Series)
from virt_knock import perturbation_map

signature = pd.read_csv("disease_vs_control.tsv", sep="\t", index_col=0).iloc[:, 0]
table = perturbation_map(
    tw.distances, tw.directions, signature,
    genes=["ETS1"],          # highlight known causal genes
    layout="signature",      # or "pca"
    save_path="perturbation_map.png",
)
print(table.head(10))        # gene, similarity (cosine), rank, percentile, x, y
```

Running several knockouts on a shared network:

```python
# Build the WT network once, then reuse it (and one heat kernel) for many knockouts
sc = scTenifoldKnkCUDA(data, transcriptome_wide=True, n_nets=10)
sc.prepare()                                   # QC, CPM, networks, WT tensor
tw = sc.run_transcriptome_wide(target_genes=["ETS1", "FOXP3", "GATA3"])
```

### Low-level API

For fine-grained control over each pipeline step:

```python
import numpy as np
import pandas as pd

from virt_knock import (
    run_qc, cpm_normalize,
    build_pc_networks, pc_network_exact, tensor_decompose_cp,
    tensor_decompose_mean, strict_direction,
    virtual_knockout, manifold_alignment, differential_regulation,
    differential_regulation_from_distances,
    heat_kernel, hk_manifold_alignment, knockout_direction,
)

# 1-2. QC and CPM normalization
qc_data = run_qc(data, min_lib_size=1000)
counts = cpm_normalize(qc_data)

# 3. PC networks (exact scTenifoldNet pcNet by default; method="randomized" for 0.4 behaviour)
networks = build_pc_networks(counts, n_nets=10, n_samp_cells=500)
# or one network directly:
# net = pc_network_exact(counts[some_cells], n_comp=3, q=0.95, gene_names=counts.index)

# 4. Tensor decomposition (CP by default; tensor_decompose_mean for 0.4 behaviour)
wt = tensor_decompose_cp(networks, gene_names=counts.index.to_numpy(), k=3)
wt_arr = strict_direction(wt.values, lambd=0).T.copy()
np.fill_diagonal(wt_arr, 0)
wt = pd.DataFrame(wt_arr, index=wt.index, columns=wt.columns)  # rows = regulators

# 5a. Manifold alignment route
ko = virtual_knockout(wt, ["Ets1"])
ma = manifold_alignment(wt, ko, d=2)
res = differential_regulation(ma, ko_genes=["Ets1"])

# 5b. Heat-kernel route (2.0): one kernel, every knockout
H = heat_kernel(wt, t=10)
dist = hk_manifold_alignment(wt, qc_data, gKO=[["Ets1"]], t=10, H=H)
res = differential_regulation_from_distances(dist.iloc[0], ko_genes=["Ets1"])
scores = knockout_direction(qc_data, gKO=[["Ets1"]], t=5)
```

## Algorithm Details

### QC and normalization

`run_qc` follows `scTenifoldNet::scQC`: it filters cells by library size, outlier status (1.5 × IQR) and mitochondrial-read ratio (`max_mt_ratio`, default 0.1; genes starting with `MT-`), and genes by detection rate and mean/sum expression. `cpm_normalize` then divides each cell by its library size (×1e6), matching `scTenifoldNet::cpmNormalization`. The QC matrix (raw counts after QC) is retained for the direction kernel, as in the R package. After QC the pipeline runs `check_memory()` (the same calibrated estimate and warning as `scTenifoldNet::checkMemory`, based on the host's available memory); use `--no-memory-check` to skip it.

### PC network construction (exact, GPU-accelerated)

The default `pc_method="exact"` ports `scTenifoldNet::pcNet` 1.4.3. For each network:

1. **Standardize** the non-constant genes across the sampled cells (mean 0, sample sd).
2. **Gram eigenbasis** — decompose the smaller of `X Xᵀ` (cells × cells) and `XᵀX` (genes × genes), giving eigenvalues `d` (descending) and `Z = QᵀX` or `Z = √d Vᵀ`.
3. **Secular equation** — for each gene, the top `n_comp` eigenpairs of the rank-one downdate `D − z zᵀ` are solved for all genes at once (origin/pole bracketing, quadratic step, bisection fallback), giving `W = Σᵢ uᵢ(uᵢᵀz)/μᵢ`.
4. **Coefficients** — `A = Wᵀ Z` (genes × genes); then diagonal zeroing, optional symmetrization, max-abs scaling and the `q` quantile edge filter (0 < q < 1; q = 0 or 1 disables filtering, as in R).

Steps 2–4 run in float64 on the GPU when CUDA is available (NumPy fallback), with the gene×gene matrix copied back once. This is the exact per-gene PCR of the R package (max |difference| ≈ 2e-15 in `scripts/validate_vs_r.py`); on real data the old randomized approximation produces a visibly different network (correlation 0.60). `pc_method="randomized"` (`--pc-method randomized`) keeps the low-rank SVD route of 0.4:

- precompute `XΩ`, rank-1 update per gene, batched QR, batched back-projection.

**Prior networks** (`prior_network=` / `--prior-network`) add a two-column regulators/targets table: a listed edge keeps its regression weight even when the q filter would remove it, an edge listed several times is weighted by its multiplicity, and unknown genes are ignored, exactly as `pcNet(priorNetwork=...)` 1.4.3 (validated to 2.3e-15).

### Tensor decomposition (CP, as scTenifoldKnk)

The stacked bootstrap networks form a genes × genes × networks tensor. `td_method="cp"` (default) runs a deterministic CANDECOMP/PARAFAC ALS with rank `td_k = 3`, `td_max_iter = 1000`, `td_max_error = 1e-5`:

```
T ≈ Σ_r λ_r a_r ∘ b_r ∘ c_r
```

The reconstructed tensor is averaged over the network dimension, rescaled to max |weight| = 1 and rounded to `td_n_decimal = 3` decimals, matching `scTenifoldNet::tensorDecomposition`. Integer seeds generate normal initial factors in R matrix order. Floating-point convergence can vary across solvers. `--td-method mean` restores the 0.4 bootstrap mean.

### Manifold alignment (`ma_method="manifold"`, default for single/multi-gene knockouts)

The WT and KO networks are embedded together in a shared `d`-dimensional space (Laplacian eigenmaps); the perturbation of each gene is the Euclidean distance between its WT and KO embeddings. One alignment is computed per knockout, which is why this route is expensive for transcriptome-wide screens.

### Heat-kernel manifold alignment (`ma_method="heat"`, default for transcriptome-wide)

The heat kernel of the WT network is computed once:

```
H = Σₖ exp(t (λₖ / λmax − 1)) vₖ vₖᵀ
```

Knocking out gene *x* removes its mean log1p(CPM) expression, which diffuses over the network:

```
Δ_g = −(mean(x) / sd(x)) · H[x, g] · sd(g)
```

The perturbation distance of gene *g* is `|Δ_g|`; for the knocked-out genes themselves it is their mean log1p(CPM). All distances come from one eigendecomposition and one matrix product, so the cost does not grow with the number of knockouts. `t` is controlled by `ma_heat_t` (`--heat-t`, default 10). Both the eigendecomposition and the `V diag(w) Vᵀ` reconstruction run on the GPU (float64). Use `heat_kernel(..., return_tensor=True)` and `hk_manifold_alignment(..., H=<tensor>)` to keep the kernel and all hk distances on the device (0.6.2); otherwise the kernel is copied back once.

### Direction of the response

`knockout_direction` uses the same diffusion on the heat kernel of the WT gene-gene **correlation** matrix of log1p(CPM) expression (default `t = 5`):

```
s_g = −Σ_x (mean(x) / sd(x)) · H[x, g] · sd(g)
```

The gene-gene Pearson correlations are computed with chunked torch.float64 on the GPU when available (NumPy fallback), which removes the last CPU-bound stage of the transcriptome-wide workflow. The sign of `s_g` is the predicted direction. In single-knockout mode the differential-regulation table reports `direction` (`"up"`/`"down"`; knocked-out genes are `"down"` by construction) and `directionScore` (signed score; NA for knocked-out genes). In transcriptome-wide mode `perturbationDirections` stores ±1/0.

In single-cell data, log1p(CPM) expression can still follow sequencing depth, which makes nearly all genes correlate positively and predicts almost every gene down. `--regress-lib-size` removes the depth axis by regressing log library size out of each gene before the correlations (off by default, as in the R package).

### Differential regulation

- **Distance** — Euclidean WT/KO embedding distance (manifold route) or `|Δ_g|` (heat route).
- **Box-Cox / Z** — a faithful port of `MASS::boxcox(d ~ 1)`: geometric-mean-scaled response, the 1000-point λ grid, Taylor series near λ = 0, and the raw power transform of scTenifoldKnk. Z-scores standardise the transformed distances (sample sd, as R's `scale`).
- **FC** — squared distance divided by the mean squared distance of the genes **not** knocked out (`gKO` genes do not inflate the expectation).
- **p-value** — chi-square (df = 1) upper-tail p-value of FC. Distances at floating-point noise level (`sqrt(eps) × max` distance/coordinate) get p = 1, as in scTenifoldKnk ≥ 1.1.4. With `--empirical-null`, p-values use a faithful port of `locfdr`'s empirical null (Efron's central MLE; the old median/MAD null is still available as `empirical_null="robust"`).
- **FDR** — Benjamini–Hochberg adjustment.

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--input` | *(required)* | Expression matrix (tsv/csv, genes × cells) |
| `-g`, `--genes` | *(required unless `--transcriptome-wide`)* | Gene name(s) to knock out (comma-separated); in transcriptome-wide mode, an optional subset |
| `-o`, `--output` | `./output` | Base output directory (timestamped subdir created) |
| `--no-timestamp` | `false` | Disable timestamped subdirectory |
| `--transcriptome-wide` | `false` | Perturb every gene (or the `-g` subset) separately |
| `--ma-method` | auto | `manifold` or `heat` (auto: manifold for single knockouts, heat for transcriptome-wide) |
| `--heat-t` | `10` | Heat-kernel diffusion time |
| `--direction` / `--no-direction` | on | Predict the direction of the response |
| `--direction-t` | `5` | Diffusion time of the direction kernel |
| `--regress-lib-size` | `false` | Regress log library size out before the direction correlations |
| `--empirical-null` | `false` | locfdr empirical-null p-values (faithful MLE port; `robust` median/MAD also available) |
| `--prior-network` | — | Two-column regulators/targets file whose edges survive the q filter |
| `--no-memory-check` | `false` | Skip the peak-memory estimate/warning after QC |
| `--no-cpm` | `false` | Skip CPM normalization (input already normalized) |
| `--signature` | — | Transcriptome-wide only: gene/score table for `perturbation_map` (needs ≥3 target genes and directions on) |
| `--enrich` | `false` | Run enrichment analysis (GSEA + ORA) after a single knockout |
| `--species` | `human` | Species for enrichment databases (`human` or `mouse`) |
| `-n`, `--n-nets` | `10` | Number of bootstrap networks |
| `-c`, `--n-cells` | `500` | Cells per subsample |
| `--all-cells` | `false` | Use all cells in every network (still `-n` networks; set `-n 1` for a single network) |
| `--no-bootstrap` | `false` | Use all cells in each network (no cell subsampling) |
| `--n-comp` | `3` | PC components per gene regression |
| `--pc-method` | `exact` | PC network solver: `exact` (scTenifoldNet pcNet) or `randomized` |
| `--td-method` | `cp` | Tensor decomposition: `cp` (as scTenifoldKnk) or `mean` |
| `--td-k` | `3` | CP rank |
| `--td-max-iter` | `1000` | CP-ALS maximum iterations |
| `--td-max-error` | `1e-5` | CP-ALS stopping tolerance |
| `--td-n-decimal` | `3` | Decimals kept after CP reconstruction |
| `--q` | `0.9` | Quantile threshold for edge pruning (R default; 0/1 disables) |
| `--strict-lambda` | `0` | Direction pruning strength (0 = off) |
| `--ma-dim` | `2` | Manifold alignment dimension |
| `--seed` | `42` | Integer seed. Set it explicitly when comparing with R (default 1). |
| `--rng-mode` | `r` | R-compatible integer seeds or legacy `numpy` |
| `--r-numerics` | off | Use R spectral alignment for comparisons sensitive to round-off |
| `--min-lib-size` | `1000` | Min library size per cell |
| `--no-outlier-filter` | `false` | Do not remove library-size outlier cells (1.5 × IQR) |
| `--max-mt-ratio` | `0.1` | Max mitochondrial read fraction per cell (negative disables) |
| `--min-percent` | `0.05` | Min fraction of cells expressing a gene |
| `--min-exp-avg` | `0.05` | Min mean expression per gene when `n_cells > 500` |
| `--min-exp-sum` | `25` | Min total expression per gene when `n_cells <= 500` |
| `--sep` | `tab` | Field separator in input file |

## Output Structure

Single/multi-gene knockout:

```
output/Ets1_n10_20260607_120000/
├── knockout_Ets1_d_regulation.csv     # Gene, Distance, boxcox_transformed_distance,
│                                      # Z, FC, p-value, adjusted_p-value, direction, directionScore
└── enrichment/                        # Only with --enrich
    ├── gsea/gsea_GO_Biological_Process_2023/ ...
    └── ora/ora_GO_Biological_Process_2023/ ...
```

Transcriptome-wide:

```
output/transcriptome_wide_n10_20260607_120000/
├── perturbation_distances.csv         # knockouts × genes (all genes)
├── perturbation_directions.csv        # knockouts × genes (+1 / -1 / 0)
├── perturbation_map.csv               # with --signature: gene, similarity, rank, percentile, x, y
└── perturbation_map.png               # with --signature
```

Signature file format: a two-column table with a gene-identifier column and a numeric score column (header names are free, e.g. `gene` / `score`), tab-separated by default (`--sep`). `perturbation_map` requires at least 3 target genes (R's `perturbationMap` drops zero profiles and needs `nrow(P) >= 3`).

## Batch Pipeline

`examples/batch_tf_knockout.py` runs virtual knockout on all TFs in a list from a shared WT network with resume support. The WT network uses the same defaults as the CLI (exact `pcNet` + CP; `--pc-method` / `--td-method` switch), and since 0.4 every TF knockout is read from **one heat kernel** (`--ma-method heat`, the default), instead of running one manifold alignment per TF:

```bash
# Heat-kernel TF screen (all distances from one kernel) + enrichment
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt

# Manifold alignment per TF (slower, original route)
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt --ma-method manifold

# 0.4-style bootstrapped networks instead of the exact/CP defaults
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt \
    --pc-method randomized --td-method mean

# GPU-only mode (skip enrichment)
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt --no-enrich
```

## R parity

The R implementations are validated by `scripts/validate_vs_r.py`, which `source()`s the scTenifoldKnk 2.0 / scTenifoldNet 1.4.3 sources directly (skipped automatically when R/`Rscript` or the sources are unavailable). With the same inputs (counts, WT network, distances, embeddings), the maximum absolute difference from R is:

| Function | max abs difference |
|:--|--:|
| `pcNet` (exact PC network, scTenifoldNet 1.4.3) | ~2e-15 |
| `pcNet` with `priorNetwork` (1.4.3) | ~1e-15 |
| GPU vs CPU exact `pcNet` | ~5e-15 |
| `heatKernel` | ~1e-15 |
| `hkManifoldAlignment` | ~3e-14 |
| `knockoutDirection` (CPU and GPU) | ~2e-14, GPU vs CPU ≤1e-10 |
| `dRegulation` (distance, Box-Cox Z, FC, p-values, direction) | ≤ 1e-8 |
| `locfdr` empirical null (delta, sigma, p) | ~7e-16 |
| `perturbationMap` (similarity, rank, percentile) | ~5e-16 |

`pytest tests -q` includes the same R parity checks (skipped when R is unavailable).

Remaining differences from the R package:

- **Tensor decomposition** uses R-compatible initial factors for integer seeds in this build. See SEEDS.md for the numerical comparison.
- Per-subsample zero-expression genes are handled as constant genes (same zero rows/columns as R's padding).
- The **PCA layout** of `perturbation_map` can differ from R by an overall sign of the axes (the singular-vector sign is arbitrary in both implementations).

## Recommendations

**Quality control.** Remove ribosomal and mitochondrial genes before building the networks; their dense co-expression modules otherwise dominate the network and the top of every knockout. Apply library-size/outlier/detection filters with `run_qc`, then e.g.:

```python
ribo_mito = data.index.str.upper().str.match(
    r"^(RP[LS][0-9]|RPLP[0-9]|RPSA|MRP[LS][0-9]|MT-|MTND[0-9]|MTCO[0-9]|MTATP[0-9]|MTCYB|MTRNR2L)")
data = data.loc[~ribo_mito]
```

**Tissues and disease data.** Build one network per cell type/state (~500+ cells), correct ambient RNA when other cell types contaminate, and use transcriptome-wide mode plus `perturbation_map` to prioritise candidate genes against a disease-vs-control signature of the same cell type.

**Genes perturbed by most knockouts** reflect a shared response rather than the knocked-out gene; the transcriptome-wide distance matrix provides this background.

**Seeds.** Network construction subsamples cells; results are reproducible for a given `--seed`. Averaging two or three seeds smooths the ranking of a single knockout.

## Limitations

- The predicted direction mainly reflects the response shared by most perturbations along the dominant WT expression program, rather than regulation specific to the knocked-out gene; accuracy varies between cell types and data sets.
- `perturbation_map` scores similarity by cosine, which is sensitive to the overall sign of a profile. Check gene-level agreement of top-ranked knockouts before interpreting them.
- Virtual knockouts prioritise candidates for experimental testing; they do not replace it.
- Heat-kernel and manifold distances are not interchangeable: rankings correlate but values differ. Use `--ma-method manifold` to reproduce the 1.x-style distances.

## Citation

If you use virt_knock, please cite:

- **Method**: Osorio, D. et al. (2022). *scTenifoldKnk: An efficient virtual knockout tool for gene function predictions via single-cell gene regulatory network perturbation.* Patterns, 3(3), 100434. [DOI: 10.1016/j.patter.2022.100434](https://doi.org/10.1016/j.patter.2022.100434)
- **Software**: virt_knock (this repository)

## License

MIT — see [LICENSE](LICENSE) for details.
