# virt_knock benchmark

- device: `cuda` (Tesla V100-SXM2-16GB)
- torch: 2.6.0+cu118, CUDA: 11.8
- platform: Windows-10-10.0.26300-SP0
- generated: 2026-10-18 22:52:55
- networks: 10 x 500 cells, n_comp=3, q=0.9, td_k=3

## Dense matmul core

832 x 42507 @ 42507 x 7901 (float32): **13.9 TFLOPS**, 40.1 ms/op

## Stages

| genes | cells | PC exact | PC randomized | CP | heat kernel | hk all KOs | direction |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1000 | 20000 | 1.4 s | 11.1 s | 53 ms | 21 ms | 187 ms | 174 ms |
| 3000 | 20000 | 1.6 s | 32.6 s | 310 ms | 221 ms | 620 ms | 651 ms |
| 5000 | 20000 | 3.2 s | 60.9 s | 1.1 s | 768 ms | 1.4 s | 1.8 s |
| 8000 | 20000 | 4.3 s | 1.7 min | 2.3 s | 2.4 s | 2.2 s | 3.8 s |

## End-to-end

- 1000 genes: single_heat_s 1.9 s, single_manifold_s 1.9 s, tw100_s 1.8 s

`PC exact` = full scTenifoldNet 1.4.3-style exact pcNet for all 10 networks; `CP` = rank-3 CP decomposition; `hk all KOs` = heat-kernel manifold alignment for every gene as a knockout; `direction` = direction kernel for every gene. Peak GPU memory per stage is in the JSON output.
