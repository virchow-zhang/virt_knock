# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 16:31:45
- networks: 10 x 500 cells, n_comp=3, q=0.9, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **14.0 TFLOPS**, 40.0 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1000 | 20000 | 2.3 s | 14.8 s | 116 ms | 31 ms | 713 ms | 723 ms |
| 3000 | 20000 | 3.9 s | 42.4 s | 345 ms | 229 ms | 1.9 s | 2.3 s |
| 5000 | 20000 | 4.6 s | 64.6 s | 848 ms | 864 ms | 2.7 s | 3.9 s |
| 8000 | 20000 | 16.5 s | 2.8 min | 2.9 s | 2.8 s | 6.7 s | 9.6 s |

## End-to-end

- 1000 genes: single_heat_s 4.2 s, single_manifold_s 3.6 s, tw100_s 3.2 s

`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
