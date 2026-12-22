# 同一整数种子的独立复现

版本 0.6.2+audit.3。两端使用相同计数矩阵、标签顺序、筛选和模型设置，各自从整数种子生成随机输入。已从真实数据和合成数据验证脚本中移除索引文件、初值文件及随机函数替换。

## 如何运行

```python
from virt_knock import scTenifoldKnkCUDA

model = scTenifoldKnkCUDA(counts, [target], random_state=42, r_numerics=True)
result = model.run()
```

命令行使用 `--seed 42 --r-numerics`。与 R 比较时显式传入同一整数。Python 保留默认 42，R 原版默认 1。指向 Rscript 可通过 PATH 或环境变量 RSCRIPT。严格模式的 Manifold 需 R 库可见的 RSpectra，本次使用 R 4.6.0、RSpectra 0.16-2 和 RhpcBLASctl。Heat 只需要基础 R。Rscript 只接收 Python 计算出来的网络矩阵和求解参数，临时二进制文件在调用后清理。严格模式会增加主机内存和 CPU 需求，不适合作为两万基因的默认路径。

默认 `r_numerics=False` 使用本地 NumPy 和 SciPy 独立生成 R 兼容随机序列，无需 R。保留 CUDA 支持，适合大规模计算。历史输出可用 `rng_mode="numpy"` 或 `--rng-mode numpy` 复查。兼容性针对整数种子、Exact PC 和 CP。明确传入 NumPy Generator 或 None 时仍使用 NumPy 的流。随机 SVD、非默认 RNGkind 和不同的 QC 设置不在等价性结论内。

## 随机数实现和验收

按 [R 默认随机数设置](https://stat.ethz.ch/R-manual/R-devel/library/base/html/Random.html) 初始化本地 MT19937 状态，使用 Rejection 离散抽样，跨网络连续消费随机数。CP 步骤从相同整数重新初始化，使用双均匀数的 Inversion 正态变换，按列填充三个因子矩阵。独立测试直接对照 Rscript，覆盖种子 0、−42、1、42、2026、2147483647，含连续抽样、无放回抽样、65536 边界和正态数。索引逐项相同，正态数按 atol=5e-15、rtol=1e-15 检查。

## 真实数据结果

使用 [10x PBMC 10k v3](https://www.10xgenomics.com/datasets/10-k-pbm-cs-from-a-healthy-donor-v-3-chemistry-3-standard-3-0-0) 全部 11,769 个细胞，按检出细胞数选取前 1,024 行并编号，固定测试第一行。每次重建 10 张网络，每张有放回抽取 500 个细胞，CP 秩为 3。使用与上版相同的容量测试过滤条件，关闭离群点过滤，最低文库量、检出率、平均表达量均设为 0。R 调用未修改的 scTenifoldKnk 2.0.0 和 scTenifoldNet 1.4.3。验证不包含外部富集。

同时测试种子 1、42、2026，各跑 Heat 和 Manifold。下表是每种实现六组对照的最差值。原始 R 结果在 Python 运行完成后才读入作比较。严格模式的谱求解器与原版共享 R 数值库，随机输入生成及网络构建仍然独立。

| 指标 | 默认 CUDA 路径 | R 谱求解模式 |
|---|---:|---:|
| WT 网络最大绝对差 | 0 | 0 |
| 距离最大绝对差 | 1.48e-13 | 3.55e-15 |
| Z 最大绝对差 | 0.5172 | 6.44e-15 |
| FC 最大绝对差 | 4.52e-7 | 4.01e-11 |
| p 值最大绝对差 | 2.44e-9 | 5.56e-15 |
| 校正 p 值最大绝对差 | 6.79e-10 | 3.48e-14 |
| 方向分数最大绝对差 | 2.03e-15 | 2.03e-15 |
| 距离排名最低 Spearman | 0.99999887 | 1 |
| 距离前 20 项重合 | 20/20 | 20/20 |
| 方向标签或 FDR < 0.05 判定不一致 | 0 | 0 |

默认求解器与 R 对接近零的距离有浮点差异。Box–Cox 变换会放大这种差异，尤其影响 Z 分数。需要逐列数值核对时使用严格模式。表中结果是实测误差，不能保证任意输入或不同版本的 BLAS、RSpectra 都逐位相同。

## 复测方法

下载地址、校验和及版本信息见 V100.md。R 源码目录和依赖见 AUDIT.md。进入源码根目录执行以下命令，每个种子只生成一次 R 参考结果。第二条命令复用的仅是比较所用的 R 输出，模型不读取它们。

```powershell
foreach ($seed in 1,42,2026) {
    python benchmark/real_parity.py ../pbmc.h5 ../seed_real ../_recon $seed --full-cells
    python benchmark/real_parity.py ../pbmc.h5 ../seed_real ../_recon $seed --full-cells --reuse-r --r-numerics
}
python -m pytest -q -rs
```

逐次指标在 benchmark/seed_validation/real.csv。数值字段为同一行标签下的最大绝对差，时间单位为秒。较早版本在 V100.md 中记录的随机输入重放数据仅供历史比较。
## 20,000 行容量回归

另用相同数据的前 20,000 行、11,769 个细胞与种子 42 在 V100 16 GB 运行默认模式，两条路径都输出 20,000 行。Manifold 31.65 秒、整卡峰值 12,358 MiB；Heat 51.26 秒、整卡峰值 14,503 MiB。每条路径运行一次。由抽样大小引起的分位数搜索退化已通过第二次精确区间校验处理，调整前后同一路径的完整输出 CSV 的 SHA-256 一致。这是 Python 容量回归，未与两万行 R 进行对照，也没有在这个规模运行严格模式。

## 软件检查

全套回归测试 170 项通过，1 项可选的 scTenifoldNet 1.3 测试跳过。独立加载 0.6.2+audit.3 的 wheel，在 CPU 上分别运行两种路径和两种数值模式，四次均正常完成。严格模式需要 Rscript。若目标 R 环境没有 RSpectra，可在 R 内运行 `install.packages("RSpectra", repos="https://cloud.r-project.org")`。本次使用工作目录下的独立 R 库，没有把依赖安装到系统 R 库。
