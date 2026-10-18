# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 13:44:59
- networks: 10 x 500 cells, n_comp=3, q=0.95, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **13.9 TFLOPS**, 40.1 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 8000 | 20000 | 33.9 s | 1.6 min | 1.9 s | 5.5 s | 3.7 s | 14.2 s |

## End-to-end


`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
