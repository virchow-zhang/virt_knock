# GPU 修复与验证记录

基于开发分支 b8b4afd，版本 0.6.2+audit.1。未更改远端默认分支。安装本地修复版请在本目录运行 `python -m pip install .`。

## 回归测试

V100 环境执行全套 pytest，153 项通过、0 项失败、1 项跳过。跳过的是可选的 scTenifoldNet 1.3 旧版对照。一个测试触发了无显著差异的提示。单独指定 CPU 后，新增对照及 CP 模块 32 项通过。

## 数值正确性

- 流形对齐使用完整有向矩阵。仅当矩阵严格对称时使用 eigh，其他情况调用 eig，按实部选取大于容差的最小特征值。排序后求解再还原原始标签顺序。非对称矩阵逆序测试比较最终距离，另有特征方程残差测试。
- CP 分解统一为 FP64。原来 4 项失败已通过，保留原容差。CP 张量占用为 8 × 网络数 × 维数² 字节。若为 10 张 20,000 阶矩阵，仅此张量即需 32 GB，16 GB V100 无法直接容纳。
- R 对照使用 CRAN 镜像 scTenifoldNet 1.4.3（bfc0885）和 scTenifoldKnk 2.0.0（8dd921d）。原验证脚本 15 项通过。新增测试在 24 × 80 合成输入上运行原始 R 函数，并在 Python 测试中重放 R 的抽样索引和 CP 初值。两条路径的网络矩阵均通过比较，Heat 和 Manifold 的校正 p 值最大绝对误差分别为 1.42e-14 和 7.24e-13。两种语言各自默认的随机流不同，相同整数种子不能保证相同输出。复特征向量的相位、重根和不同求解器仍可能引入差异。
- 复测可用 `python -m pytest -q -rs` 和 `python scripts/validate_vs_r.py`。将 R 源码目录放在仓库相邻的 _recon/scTenifoldKnk 与 _recon/scTenifoldNet，或设置 SCTENIFOLDKNK_R_DIR 指向前者。需要 Rscript、Matrix、MASS、cli、ps、RSpectra、RhpcBLASctl 和 locfdr 及其依赖。

## 性能

使用 `python benchmark/compare_devices.py results`。Windows、PyTorch 2.12.0+cu126、V100 16 GB，CPU 8 线程。各用三个独立进程，CPU 日志全部确认 CUDA 不可见。合成输入 1000 × 5000，每次 3 张网络，每张抽样 500。报告预热各阶段后的端到端中位数，含网络重建，不含数据生成、外部富集和文件写入。

| 路径 | CPU | GPU | CPU 时间 / GPU 时间 |
|---|---:|---:|---:|
| Heat | 1.134 s | 0.568 s | 1.99× |
| Manifold | 2.483 s | 1.523 s | 1.63× |
| TW100 | 1.138 s | 0.619 s | 1.84× |

三轮端到端窗口包含各路径之间的清理时间。每 200 ms 采样物理 GPU 0，共 46 次，整卡平均忙碌率 23.9%，峰值 PyTorch 已分配显存 0.263 GB。采样值包括同卡其他工作，采样窗口可能重叠。此脚本面向单卡机器。原始结果见 [记录](benchmark/audit/summary.json)。

一般稠密特征分解可能包含 CPU 工作，计算量随维数立方增长。未验证真实数据或两万维端到端性能，不能从这些测量推断普遍加速倍数。
