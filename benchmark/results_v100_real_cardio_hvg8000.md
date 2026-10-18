# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 14:06:37
- networks: 10 x 500 cells, n_comp=3, q=0.9, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **13.4 TFLOPS**, 41.7 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 7627 | 11492 | 33.2 s | 89.6 s | 1.9 s | 4.6 s | 2.2 s | 9.1 s |

## End-to-end


`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
