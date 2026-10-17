# virt_knock — CUDA-Native Single-Cell Virtual Gene Knockout

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

GPU-accelerated implementation of the **scTenifoldKnk** algorithm (Osorio et al., *Patterns*, 2022) for predicting gene function via single-cell gene regulatory network perturbation.

> **v0.4.0 — tracks scTenifoldKnk 2.0**: predicted **direction** of the response, **heat-kernel manifold alignment** that scores every knockout from one kernel, and **transcriptome-wide perturbation maps** against a reference signature.
> GPU acceleration for PC network construction, manifold alignment and the heat kernel. Scales to large scRNA-seq matrices on a single GPU (CPU fallback).

---

## What is new in 0.4.0 (scTenifoldKnk 2.0 parity)

| scTenifoldKnk 2.0 feature | virt_knock implementation | CLI |
|:--|:--|:--|
| Direction of each gene's response (`knockoutDirection`) | `knockout_direction()`; `direction` / `directionScore` columns of the differential-regulation table | `--direction` (default), `--direction-t`, `--regress-lib-size` |
| Heat manifold alignment: all knockouts from one heat kernel of the WT network (`heatKernel`, `hkManifoldAlignment`) | `heat_kernel()`, `hk_manifold_alignment()`; `ma_method="heat"` | `--ma-method heat`, `--heat-t` |
| Transcriptome-wide perturbation (`transcriptomeWide`) | `scTenifoldKnkCUDA.run_transcriptome_wide()`, `TranscriptomeWideResult` | `--transcriptome-wide` |
| Perturbation map against a signature (`perturbationMap`) | `perturbation_map()` with `signature` and `pca` layouts | `--signature FILE` |

This release also fixes and aligns the pre-existing pipeline with scTenifoldKnk:

- **CPM normalization** after QC (`cpm_normalize`), as in the R pipeline. Use `--no-cpm` when the input is already normalized (the pre-0.4 behaviour).
- **Box-Cox statistics now follow `MASS::boxcox`** (geometric-mean scaling, Taylor series near λ = 0, same 1000-point grid), so Z-scores match the R package.
- **Floating-point noise rule** (scTenifoldKnk ≥ 1.1.4): distances at the level of floating-point noise get p = 1 instead of being ranked as hits.
- **Knocked-out genes are excluded** from the FC expectation by identity (already present, now documented and tested).
- Optional **empirical null** (`--empirical-null`) as a robust approximation of `locfdr` (see *R parity* below).

---

## How It Works

```
Expression matrix          PC networks (bootstrap)        WT / KO comparison        Differential regulation        Enrichment
(genes × cells)    ──►     (GPU randomized SVD)    ──►    manifold alignment   ──►  Box-Cox Z + chi-square   ──►  GSEA + ORA
        │                          │                       or heat kernel             + FDR + direction
        ▼                          ▼                              │
   QC + CPM                tensor decomposition                  ├──► direction kernel (knockoutDirection)
                               (bootstrap mean)                   └──► transcriptome-wide: one kernel, all knockouts
                                                                          └──► perturbation_map vs signature
```

The algorithm builds multiple gene regulatory networks from bootstrapped cell subsets, averages them into a WT tensor, simulates a knockout by zeroing the target gene's outgoing edges, then measures the response of every gene — either by non-linear manifold alignment of the WT/KO networks or, in 2.0 style, from the heat kernel of the WT network.

## Why CUDA?

The computational bottleneck is **PC network construction**: for each gene, regress it on all other genes via a low-rank SVD. On a typical scRNA-seq matrix (8,000 genes × 42,000 cells) the core operation is:

```
M = Qᵀ @ X      (832 × 42,507) @ (42,507 × 7,901)  =  559 GFLOPs per batch
                                                         × 124 batches
                                                         ─────────────────
                                                         69 TFLOPs total
```

| Backend | Throughput (FP32) | Per-batch latency | PC network (est.) |
|---------|------------------:|------------------:|------------------:|
| **GPU (V100)** | **14.1 TFLOPS** | 39.5 ms | **22.5 s** |
| CPU (MKL, 12-core) | 496 GFLOPS | 1,128 ms | ~160 s |
| **Speedup** | — | **29×** | **~7×** |

> Measured on a TESLA V100-16GB (14.1 TFLOPS peak FP32) vs an Intel Xeon (496 GFLOPS MKL). Matrix: (832 × 42,507) @ (42,507 × 7,901) = 559 GFLOPs per batch.

The 2.0 heat-kernel route removes the per-knockout alignment entirely: **one** `eigh` of the WT network (GPU) plus one matrix product produce the perturbation distances of *every* gene as a knockout. This is the mode to use for screens over hundreds or thousands of genes.

## Installation

```bash
# Requires PyTorch with CUDA (see https://pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# Install virt_knock with enrichment support
pip install "virt_knock[enrich] @ git+https://github.com/virchow-zhang/virt_knock.git"

# With perturbation-map plotting
pip install "virt_knock[enrich,plot] @ git+https://github.com/virchow-zhang/virt_knock.git"

# Minimal install (no enrichment / plotting)
pip install git+https://github.com/virchow-zhang/virt_knock.git
```

Or from source:

```bash
git clone https://github.com/virchow-zhang/virt_knock.git
cd virt_knock
pip install -e ".[enrich,plot]"
```

The package runs on CPU when CUDA is unavailable (slower for large networks).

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

# Transcriptome-wide: knock out every gene of the network, read from one heat kernel
virt_knock -i expression.tsv --transcriptome-wide

# Transcriptome-wide for selected genes, ranked against a disease-vs-control signature
virt_knock -i expression.tsv --transcriptome-wide -g ETS1,FOXP3 \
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
    build_pc_networks, tensor_decompose_mean, strict_direction,
    virtual_knockout, manifold_alignment, differential_regulation,
    differential_regulation_from_distances,
    heat_kernel, hk_manifold_alignment, knockout_direction,
)

# 1-2. QC and CPM normalization
qc_data = run_qc(data, min_lib_size=1000)
counts = cpm_normalize(qc_data)

# 3. PC networks (GPU)
networks = build_pc_networks(counts, n_nets=10, n_samp_cells=500)

# 4. Tensor decomposition (bootstrap mean, see note below)
wt = tensor_decompose_mean(networks, counts.index.to_numpy())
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

`run_qc` filters cells by library size and outlier status, and genes by detection rate and mean/sum expression. `cpm_normalize` then divides each cell by its library size (×1e6), matching `scTenifoldNet::cpmNormalization`. The QC matrix (raw counts after QC) is retained for the direction kernel, as in the R package.

### PC network construction (GPU-accelerated)

For each gene *k*, we regress its expression vector **y** on all other genes **X₍₋ₖ₎** using **randomized low-rank SVD**:

1. Precompute **XΩ** (random projection, one matmul)
2. For each gene *k*: rank-1 update **X₍₋ₖ₎Ω = XΩ − outer(xₖ, ωₖ)**
3. Batch QR decompositions (64 genes per batch)
4. Batch back-projection **QᵀX** as one large matmul

This reduces the per-gene cost from O(cells × genes) to O(cells × rank + genes × rank²). The R package uses an exact per-gene PCR solved from the Gram eigendecomposition; this implementation uses a randomized low-rank approximation for throughput. Rankings of genes are preserved in practice, but networks are not bit-identical to R.

### Tensor decomposition

Bootstrap networks are averaged element-wise and rescaled to max |weight| = 1. The R package applies a rank-`td_K` CP decomposition before averaging; this implementation approximates the denoised network by the bootstrap mean for speed and memory. The approximation is documented here rather than claimed to be mathematically equivalent.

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

The perturbation distance of gene *g* is `|Δ_g|`; for the knocked-out genes themselves it is their mean log1p(CPM). All distances come from one eigendecomposition and one matrix product, so the cost does not grow with the number of knockouts. `t` is controlled by `ma_heat_t` (`--heat-t`, default 10).

### Direction of the response

`knockout_direction` uses the same diffusion on the heat kernel of the WT gene-gene **correlation** matrix of log1p(CPM) expression (default `t = 5`):

```
s_g = −Σ_x (mean(x) / sd(x)) · H[x, g] · sd(g)
```

The sign of `s_g` is the predicted direction. In single-knockout mode the differential-regulation table reports `direction` (`"up"`/`"down"`; knocked-out genes are `"down"` by construction) and `directionScore` (signed score; NA for knocked-out genes). In transcriptome-wide mode `perturbationDirections` stores ±1/0.

In single-cell data, log1p(CPM) expression can still follow sequencing depth, which makes nearly all genes correlate positively and predicts almost every gene down. `--regress-lib-size` removes the depth axis by regressing log library size out of each gene before the correlations (off by default, as in the R package).

### Differential regulation

- **Distance** — Euclidean WT/KO embedding distance (manifold route) or `|Δ_g|` (heat route).
- **Box-Cox / Z** — a faithful port of `MASS::boxcox(d ~ 1)`: geometric-mean-scaled response, the 1000-point λ grid, Taylor series near λ = 0, and the raw power transform of scTenifoldKnk. Z-scores standardise the transformed distances (sample sd, as R's `scale`).
- **FC** — squared distance divided by the mean squared distance of the genes **not** knocked out (`gKO` genes do not inflate the expectation).
- **p-value** — chi-square (df = 1) upper-tail p-value of FC. Distances at floating-point noise level (`sqrt(eps) × max` distance/coordinate) get p = 1, as in scTenifoldKnk ≥ 1.1.4. With `--empirical-null`, p-values use an empirical null `N(median(z), 1.4826·MAD(z))` instead (a robust approximation of `locfdr`).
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
| `--empirical-null` | `false` | Robust empirical null p-values (approximation of `locfdr`) |
| `--no-cpm` | `false` | Skip CPM normalization (input already normalized) |
| `--signature` | — | Transcriptome-wide only: gene/score table for `perturbation_map` |
| `--enrich` | `false` | Run enrichment analysis (GSEA + ORA) after a single knockout |
| `--species` | `human` | Species for enrichment databases (`human` or `mouse`) |
| `-n`, `--n-nets` | `10` | Number of bootstrap networks |
| `-c`, `--n-cells` | `500` | Cells per subsample |
| `--all-cells` | `false` | Use all cells (equivalent to `--no-bootstrap` with `-n 1`) |
| `--no-bootstrap` | `false` | Use all cells in each network (no cell subsampling) |
| `--n-comp` | `3` | PC components per gene regression |
| `--q` | `0.95` | Quantile threshold for edge pruning |
| `--strict-lambda` | `0` | Direction pruning strength (0 = off) |
| `--ma-dim` | `2` | Manifold alignment dimension |
| `--seed` | `42` | Random seed |
| `--min-lib-size` | `1000` | Min library size per cell |
| `--min-percent` | `0.05` | Min fraction of cells expressing a gene |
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

Signature file format: a two-column table (header `gene` / `score`) or a single score column with gene names in the index; tab-separated by default (`--sep`).

## Batch Pipeline

`examples/batch_tf_knockout.py` runs virtual knockout on all TFs in a list from a shared WT network with resume support. Since 0.4 it can read every TF knockout from **one heat kernel** (`--ma-method heat`, the default), instead of running one manifold alignment per TF:

```bash
# Heat-kernel TF screen (all distances from one kernel) + enrichment
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt

# Manifold alignment per TF (slower, original route)
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt --ma-method manifold

# GPU-only mode (skip enrichment)
python examples/batch_tf_knockout.py -m expr.csv.gz -o ./output_batch --tf-list tf_list.txt --no-enrich
```

## R parity

The 2.0 features are validated against the R sources by `scripts/validate_vs_r.py` (skipped automatically when R/`Rscript` or the scTenifoldKnk sources are unavailable). With the same inputs (WT network, QC counts, distances, embeddings), the maximum absolute difference from R is:

| Function | max abs difference |
|:--|--:|
| `heatKernel` | ~1e-15 |
| `hkManifoldAlignment` | ~3e-14 |
| `knockoutDirection` | ~2e-14 |
| `dRegulation` (distance, Box-Cox Z, FC, p-values, direction) | ≤ 1e-8 |
| `perturbationMap` (similarity, rank, percentile) | ~5e-16 |

`pytest tests -q` includes the same R parity checks (skipped when R is unavailable).

Remaining differences from the R package:

- **Tensor decomposition** is the bootstrap mean, not a rank-`td_K` CP decomposition.
- **PC networks** use a randomized low-rank SVD, not the exact per-gene PCR of `scTenifoldNet`; per-subsample gene dropping and prior networks are not implemented.
- **QC** does not implement the mitochondrial-read fraction filter (`maxMTratio`) or `checkMemory`; remove ribosomal/mitochondrial genes explicitly (see Recommendations).
- **Empirical null** is a robust median/MAD approximation of `locfdr::locfdr`, not a bit-exact port.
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
