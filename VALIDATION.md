# Validation and handoff

Run the commands below from the extracted project root with Python 3.10+
and PyTorch installed. The regression suite uses synthetic expression data
and offline mocks for enrichment. The CPU tests require no R installation.

```bash
python -m pip install . pytest
python -m pytest -q
python -m pytest -q -s tests/test_reference.py
```

## R reference data

The fixtures use R 4.2.3, RSpectra 0.16-1, RhpcBLASctl 0.23-42, Matrix,
MASS and cli. The original functions were sourced directly from these
CRAN mirrors. The identifiers below are the Git blob IDs.

| Reference function | Source | Blob ID |
|---|---|---|
| pcNet | [scTenifoldNet 1.4.3](https://github.com/cran/scTenifoldNet/blob/1.4.3/R/pcNet.R) | bd34ffcf90c6afed9de1f860ab3952a791ac3d39 |
| manifoldAlignment | [scTenifoldNet 1.4.3](https://github.com/cran/scTenifoldNet/blob/1.4.3/R/manifoldAlignment.R) | 5ffb383a64a54e2d0b2bc47fe7250ed429cf720a |
| dRegulation | [scTenifoldKnk 2.0.0](https://github.com/cran/scTenifoldKnk/blob/2.0.0/R/dRegulation.R) | 1c36a7dc4d32907bb2d333b247634f50af8eb47d |

To regenerate the CSV fixtures, run `Rscript --vanilla tests/reference/generate.R`
with those versions installed. Alternatively supply a folder containing
the three source files as described at the top of the R script.

The 12-gene test exercises regression with full projection width. Alignment
and differential regulation are checked independently on a shared WT matrix.
The 300-gene directed network checks the iterative eigensolver on a sparse
fixture. These tests do not establish whole-pipeline equivalence to R.
The mean network, random projections, QC defaults and treatment of complex
eigenvectors are documented in the README.

## Observed CPU results

On an Apple Silicon Mac with Python 3.14.5 and PyTorch 2.16.0, the maximum
absolute PC coefficient difference from R was 4.30e-6. For the same WT,
the 12-gene ranks matched and the maximum adjusted p-value difference was
1.68e-13. On the 300-gene fixture both implementations ranked G003, G001,
and G002 first and identified exactly these three genes at FDR < 0.05.
The maximum absolute distance discrepancy was 4.45e-16.

The largest sparse-fixture Z difference was 0.000768 at G120, with distances
of 7.56e-15 and 7.61e-15. The power transform magnifies tiny differences
at that scale. The sparse comparison permits 0.01 standard deviations for
Z only. Using the same R distances gave maximum absolute Z error below
7e-15, checked separately with an absolute tolerance of 1e-10.

## NVIDIA server checks

Use a CUDA-enabled PyTorch environment. The first check fails if no GPU
is visible, so a CPU fallback cannot be mistaken for CUDA validation.

```bash
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python -m pytest -q -rs
python benchmark/bench.py --genes 300 --cells 500 --nets 2 --repeat 3
python benchmark/bench.py --device cuda --genes 1000 --cells 1000 --nets 2 --repeat 3
```

The CUDA test checks the PC coefficients against the R fixture. Log the device,
PyTorch and CUDA versions, median times, peak allocation and any skipped tests.
The benchmark covers QC through differential regulation, including CPU alignment.
For independent randomized projections on CPU and GPU, identical seeds alone do
not guarantee the same samples of random numbers. Compare full-rank controls first.

## Measured RTX 4090 results

The server ran 24 tests, including two CUDA coefficient comparisons against
R. The Mac ran 22 tests and skipped those two. Hardware and runtime were one
RTX 4090, driver 595.80, Python 3.12.11, PyTorch 2.13.0+cu132, NumPy 2.3.5,
pandas 3.1.2, SciPy 1.18.1, four OpenMP/BLAS threads and a 56 GiB RAM limit.

The synthetic workload uses 500 cells, one network, three components, q=0.95
and a single target correlated with the first tenth of the genes. Measurements
include QC, network construction, KO, CPU alignment and scoring, excluding
startup, file I/O, data generation and enrichment.

| Genes | CUDA SVD seconds | CUDA Gram seconds | SVD / Gram peak tensor MiB | SVD / Gram peak RSS MiB |
|---:|---:|---:|---:|---:|
| 2,000 | 2.82 | 1.00 | 235 / 228 | 1,217 / 1,249 |
| 5,000 | 7.15 | 2.60 | 337 / 320 | 1,570 / 1,610 |
| 10,000 | 21.82 | 12.12 | 660 / 626 | 2,875 / 2,915 |
| 20,000 | 66.93 | 40.40 | 1,876 / 1,844 | 7,993 / 8,033 |

Each stress case was timed once in a fresh process. Peak allocated CUDA tensor
memory excludes the driver and some library workspaces. At 20,000 genes the
Gram run spent 28.1 seconds in CPU alignment. Do not extrapolate the memory
or speed to other cell counts, bootstrap sizes, networks or real datasets.

For 2,000 genes with one warmup and three timed runs, the CPU medians were
3.0093 s (SVD) and 0.8222 s (Gram), and the CUDA medians were 2.4351 s and
0.6267 s. On CUDA the two solvers agreed on all 20 top genes as a set and
all 28 FDR hits. Spearman correlation of distances was 0.99244. Small
coefficient differences can change pruning and ranking. Keep SVD as the
reference for sensitivity checks.

Run each stress case from the project root with the following commands.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for solver in svd gram; do
  for genes in 2000 5000 10000 20000; do
    python benchmark/scale.py --device cuda --genes "$genes" --cells 500 --pc-solver "$solver"
  done
done
```
