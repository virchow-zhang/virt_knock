# virt_knock — CUDA-Accelerated Single-Cell Virtual Gene Knockout

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-optional-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

A Python workflow based on **scTenifoldKnk** (Osorio et al., 2022).
It models perturbations in single-cell gene regulatory networks. PyTorch uses
CUDA for PC network construction when available and falls back to CPU otherwise.
The directed alignment and statistics run on CPU.

## How it works

1. Filter a genes × cells expression matrix.
2. Fit randomized principal component regressions to bootstrap samples.
3. Average network weights and transpose so rows represent outgoing effects.
4. Clear the target rows and compare the resulting network with the original.
5. Rank genes by the distance between their paired embeddings and compute
   chi-square p-values with Benjamini–Hochberg adjustment.
6. Optionally run GSEA and ORA. ORA requires at least three distinct genes
   passing the specified adjusted p-value cutoff. No nominal fallback is applied.

**Method scope.** This variant uses the mean of the fitted networks. The
[reference R pipeline](https://github.com/cran/scTenifoldKnk/blob/master/R/scTenifoldKnk.R)
fits a low-rank CP tensor before averaging and rounding. QC, sampling, and
randomized projection can also differ. Interpret results as model predictions.
A high target rank is not a validation criterion.

## Installation

From the root of this source tree, use Python 3.10+ and a compatible PyTorch build.
For NVIDIA hardware, install the appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/)
for the machine first.

```bash
python -m pip install .
# Optional enrichment dependencies
python -m pip install ".[enrich]"
```

## Quick Start

### CLI

```bash
# Knock out ETS1 with default bootstrap (10 nets × 500 cells)
virt_knock -i expression.tsv -g ETS1

# Use all cells with multiple random projections
virt_knock -i expression.tsv -g ETS1 --no-bootstrap -n 10

# Knock out with automatic enrichment analysis (GSEA + ORA, human pathways)
virt_knock -i expression.tsv -g ETS1 --no-bootstrap -n 10 --enrich

# Knock out with mouse-specific enrichment (e.g. for mouse datasets)
virt_knock -i expression.tsv -g Ets1 --no-bootstrap -n 10 --enrich --species mouse

# Knock out multiple genes
virt_knock -i expression.tsv -g ETS1,FOXP3 -n 10 -c 500

# Custom output directory (timestamped by default)
virt_knock -i expression.tsv -g ETS1 -o ./results
```

> **Note**: Output directories are automatically timestamped (e.g., `output/ETS1_n10_20260607_120000/`).
> Use `--no-timestamp` to disable.
>
With `--all-cells`, one network is built by default. An explicit `-n`
overrides this. With `--no-bootstrap`, the default remains ten networks.
Unknown or ambiguous gene names stop the CLI before analysis.

### Python API

```python
import pandas as pd
from virt_knock import scTenifoldKnkCUDA

# Load expression matrix (genes × cells)
data = pd.read_csv("expression.tsv", sep="\t", index_col=0)

# Run virtual knockout
sc = scTenifoldKnkCUDA(
    data=data,
    ko_genes=["Ets1"],
    n_nets=10,          # bootstrap networks
    n_samp_cells=500,   # cells per subsample
    n_comp=3,           # PC components
    q=0.95,             # edge pruning threshold
)
result = sc.run()

# Top differentially regulated genes
print(result.head(20))
# Save results
result.to_csv("knockout_results.csv")

# Run enrichment analysis (requires `pip install virt_knock[enrich]`)
from virt_knock import run_enrichment_all, resolve_enrichr_libraries

# Human (default)
run_enrichment_all(
    dreg_df=result,
    out_dir="./enrichment_human",
    ora_p_cutoff=0.05,  # adjusted p-value threshold for ORA
)

# Mouse
run_enrichment_all(
    dreg_df=result,
    out_dir="./enrichment_mouse",
    species="mouse",
)

# Custom libraries (fully override species presets)
run_enrichment_all(
    dreg_df=result,
    out_dir="./enrichment_custom",
    gsea_libraries=["KEGG_2021_Human", "Reactome_2022"],
    ora_libraries=["KEGG_2021_Human"],
)

# Resolve library names for a species programmatically
gsea_libs, ora_libs = resolve_enrichr_libraries("mouse")
print(gsea_libs)  # ['GO_Biological_Process_2023', 'KEGG_2019_Mouse', 'Reactome_2022']
```

### Low-level API

For fine-grained control over each pipeline step:

```python
from virt_knock import (
    run_qc,
    iter_pc_networks,
    tensor_decompose_mean,
    prepare_wt,
    virtual_knockout,
    manifold_alignment,
    differential_regulation,
)

# 1. QC
qc_data = run_qc(data, min_lib_size=1000)

# 2. Stream PC networks (CUDA or CPU)
networks = iter_pc_networks(qc_data, n_nets=10, n_samp_cells=500)

# 3. Average and orient the network
wt_tensor = prepare_wt(tensor_decompose_mean(networks, qc_data.index))

# 4. Knockout
ko_tensor = virtual_knockout(wt_tensor, ["Ets1"])

# 5. Directed manifold alignment (CPU)
ma = manifold_alignment(wt_tensor, ko_tensor, d=2)

# 6. Differential regulation
result = differential_regulation(ma, ko_genes=["Ets1"])

# 7. Enrichment analysis (optional, requires gseapy)
from virt_knock import run_gsea_prerank, run_ora_enrichr

# GSEA: rank all genes by Z-score
run_gsea_prerank(result, out_dir="./gsea")

# ORA: test significant genes against pathway databases
sig_genes = result[result["adjusted_p-value"] < 0.05]["Gene"].tolist()
run_ora_enrichr(sig_genes, out_dir="./ora")
```

## Algorithm Details

### PC Network Construction (GPU-accelerated)

For each gene *k*, we regress its expression vector **y** on all other genes **X₍₋ₖ₎** using **randomized low-rank SVD**:

**Key optimisation** — Instead of computing SVD of **X₍₋ₖ₎** for each gene independently (which would require ~8,000 expensive decompositions), we:

1. Precompute **XΩ** (random projection, one matmul)
2. For each gene *k*: compute the rank-1 update **X₍₋ₖ₎Ω = XΩ − outer(xₖ, ωₖ)**
3. Batch the QR decompositions (64 genes per batch) using `torch.linalg.qr`
4. Batch the back-projection **QᵀX** as a single large matmul

The projection width is capped by the sample dimensions. Set `n_comp`
between 1 and `min(n_cells - 1, n_genes - 1)` for each sample. The high-level
API streams networks into one accumulator. `build_pc_networks` still returns
a list when all individual networks are needed.

### Optional batched regression

The default solver is `svd`. Set `--pc-solver gram` (Python API
`pc_solver="gram"`) to fit a batch of projected regressions via small
double-precision symmetric Gram matrices. This experimental option targets
CUDA throughput. The directed network alignment uses the same general
eigensolver in either mode. Building the Gram matrix squares the condition
number. Minor differences can move edges across the pruning threshold, so
check the sensitivity of your conclusions before switching solvers.
Batch cache keys include the solver.

### Directed alignment

The WT and KO networks need not be symmetric. We use a double-precision
general eigensolver with a column-degree Laplacian. For more than 256 genes
and small embedding dimensions, a matrix-free SciPy ARPACK solver avoids
constructing the full coupled matrix. Complex modes retain their imaginary
components so distances are invariant to eigenvector phase. The R implementation
takes real parts, so complex spectra can yield different scores.
If the KO clears no edges, the result has zero distances and p-values of one.

### Tests and benchmark

```bash
python -m pip install pytest
python -m pytest -q
python benchmark/bench.py --genes 300 --cells 500 --nets 2 --repeat 3
```

The benchmark reports median elapsed time after warm-up, excluding file I/O
and enrichment. It prints a ratio only when both CPU and CUDA runs complete.
Use `--device cuda` to require GPU execution. See [VALIDATION.md](VALIDATION.md)
for the R reference cases and the CUDA checklist.

## Batch pipeline

```bash
python examples/batch_tf_knockout.py -m matrix.csv.gz -l tfs.txt -o results --no-enrich
python examples/batch_tf_knockout.py -m matrix.csv.gz -l tfs.txt -o results -n 20 -s 1000 --n-comp 5
```

Provide a CSV with genes in rows. Use `--cells-in-rows` only when needed.
The TF file contains one symbol per line. Omitting it uses online discovery
and requires gseapy, even with `--no-enrich`. Enrichment uses external services.

The WT manifest checks input content, QC, network parameters, seed, version,
source, and cached file content. A WT rebuild invalidates downstream results.
Each TF records its differential regulation and enrichment progress separately.
A failed enrichment can resume from its saved scores. Summaries include
verified cached entries for the requested TF list. Use `--force-wt` to rebuild
everything, or `--no-resume` to recompute TF results using the validated WT.
Keep unrelated runs in separate directories. Older untracked files are left in place.

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--input` | *(required)* | Expression matrix (tsv/csv, genes × cells) |
| `-g`, `--genes` | *(required)* | Gene name(s) to knock out (comma-separated) |
| `-o`, `--output` | `./output` | Base output directory (timestamped subdir created) |
| `--no-timestamp` | `false` | Disable timestamped subdirectory |
| `--enrich` | `false` | Run enrichment analysis (GSEA + ORA) after knockout |
| `--species` | `human` | Species for enrichment databases (`human` or `mouse`) |
| `-n`, `--n-nets` | `10` | Number of bootstrap networks |
| `-c`, `--n-cells` | `500` | Cells per subsample |
| `--all-cells` | `false` | Use all cells, defaulting to one network unless `-n` is set |
| `--no-bootstrap` | `false` | Use all cells in each network (no cell subsampling) |
| `--pc-solver` | `svd` | Regression solver, `svd` or experimental `gram` |
| `--n-comp` | `3` | PC components per gene regression |
| `--q` | `0.95` | Quantile threshold for edge pruning |
| `--strict-lambda` | `0` | Direction pruning strength (0 = off) |
| `--ma-dim` | `2` | Manifold alignment dimension |
| `--seed` | `42` | Random seed |
| `--min-lib-size` | `1000` | Min library size per cell |
| `--min-percent` | `0.05` | Min fraction of cells expressing a gene |
| `--sep` | `tab` | Field separator in input file |

## Output Structure

```
output/Ets1_n10_20260607_120000/
├── knockout_Ets1_d_regulation.csv     # Differential regulation (7 columns: Gene, Distance, boxcox_transformed_distance, Z, FC, p-value, adjusted_p-value)
└── enrichment/                          # Only when --enrich is used
    ├── gsea/
    │   ├── gsea_GO_Biological_Process_2023/
    │   ├── gsea_KEGG_2021_Human/       # Human default; KEGG_2019_Mouse for --species mouse
    │   └── gsea_Reactome_2022/
    └── ora/
        ├── ora_GO_Biological_Process_2023/
        ├── ora_KEGG_2021_Human/
        └── ora_Reactome_2022/
```

## Input Format

Expression matrix as a **tab-separated** file:

| Gene | Cell_1 | Cell_2 | ... | Cell_N |
|------|--------|--------|-----|--------|
| Xkr4 | 0.0 | 0.0 | ... | 1.2 |
| Ets1 | 3.5 | 2.1 | ... | 0.0 |
| ... | ... | ... | ... | ... |

- First column: gene names (unique)
- First row: cell barcodes
- Values: raw or normalised expression counts

## Citation

If you use virt_knock, please cite:

- **Method**: Osorio, D. et al. (2022). *scTenifoldKnk: An efficient virtual knockout tool for gene function predictions via single-cell gene regulatory network perturbation.* Patterns, 3(3), 100434. [DOI: 10.1016/j.patter.2022.100434](https://doi.org/10.1016/j.patter.2022.100434)
- **Software**: virt_knock (this repository)

## License

MIT — see [LICENSE](LICENSE) for details.
