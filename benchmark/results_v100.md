# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 13:39:14
- networks: 10 x 500 cells, n_comp=3, q=0.95, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **13.9 TFLOPS**, 40.1 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1000 | 20000 | 2.4 s | 10.5 s | 42 ms | 33 ms | 546 ms | 746 ms |
| 3000 | 20000 | 8.4 s | 30.2 s | 263 ms | 449 ms | 1.4 s | 2.8 s |
| 5000 | 20000 | 16.4 s | 53.5 s | 768 ms | 1.6 s | 2.4 s | 6.0 s |

## End-to-end

- 1000 genes: single_heat_s 3.3 s, single_manifold_s 2.8 s, tw100_s 3.4 s

`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
