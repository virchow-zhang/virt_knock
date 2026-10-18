# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 17:09:29
- networks: 10 x 500 cells, n_comp=3, q=0.9, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **14.0 TFLOPS**, 40.0 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1000 | 20000 | 1.2 s | 10.2 s | 54 ms | 24 ms | 274 ms | 143 ms |
| 3000 | 20000 | 1.5 s | 30.8 s | 293 ms | 239 ms | 956 ms | 685 ms |
| 5000 | 20000 | 2.8 s | 53.6 s | 814 ms | 879 ms | 1.7 s | 1.5 s |
| 8000 | 20000 | 4.8 s | 1.7 min | 2.8 s | 2.5 s | 4.0 s | 3.9 s |

## End-to-end

- 1000 genes: single_heat_s 1.9 s, single_manifold_s 1.7 s, tw100_s 1.9 s

`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
