# 实验定义与解释边界

## 研究问题

保留 TRL 的轨迹三元组训练目标，改成可复用嵌入的双塔 critic，再添加有数据支持的单侧传递一致性，能否在同等训练时间下改善长时域目标到达？它是待验证的研究原型，不是已证明更快收敛或已有 benchmark 结果的算法。

令状态动作嵌入为 φ(s,a)，目标嵌入为 ψ(g)，在线值为

`Qθ(s,a,g) = sigmoid(φθ(s,a)ᵀ ψθ(g) / sqrt(d))`。

对 batch 的 B 个状态动作、前 G 个目标和 K 个已记录 bridge 候选，目标为

`Yᵢⱼ = stop_gradient(max over supported k [Q̄(sᵢ,aᵢ,wₖ) Q̄(wₖ,aₖ,gⱼ)])`，

辅助损失为 `mean_supported [relu(Yᵢⱼ − Qθ(sᵢ,aᵢ,gⱼ))²]`（各 ensemble 独立预测后平均）。短至相邻一步的两段由已记录时序和 discount 锚定。最终 `L = L_TRL + λ L_consistency`；λ=0 就是同一双塔网络的消融，λ 默认 1，需后续独立验证。

**支持掩码很保守**：起点、bridge、目标必须来自同一条已记录轨迹且索引严格满足 `start < bridge < goal`。不能把任意 embedding 相似点当作可拼接的物理状态；未支持的配对不贡献该辅助损失，也不被视为负样本。本版没有跨轨迹 stitching 证据或实现。桥用数据集真实动作，目标梯度停止；若有效候选稀少，辅助项可能几乎无效。应监控 `train/critic/consistency/valid_pairs`、`train/critic/consistency/active_violation_fraction`、`train/critic/consistency/target_mean` 和 `train/critic/consistency/loss`。

## 四组控制与固定条件

| 方法 | Critic | 额外一致性 |
| --- | --- | --- |
| TRL | 上游拼接 critic | 无 |
| CRL | 上游双塔 contrastive critic | 无 |
| Dual TRL | 新双塔、原 TRL loss | λ=0 |
| Transitive TRL | 与 Dual 相同 | λ=1 |

使用两个完整状态任务，各三种 seed，共 24 个连续单作业。每作业 8×H100 80GB、全局更新 1,000,000 次。所有方法在同一 profile 内固定 batch/width/depth；双塔固定 latent。保持对应上游学习目标与 actor 损失形式，TRL 分支统一使用 RPG actor以避免不同 flow 拒绝采样推理的混杂；`actor_bc_weight=1.0` 对齐四方法的行为克隆项权重，覆盖上游 TRL 的 0.03，因而不是原论文超参数复现。**CRL 和 TRL 原有目标采样/值参数化不完全相同**，所以跨算法比较是完整基线比较，不能把全部差异归因于矩阵辅助项；Dual vs Transitive 才是该辅助项的直接控制。

相同宽深的单塔与双塔参数量不同，CRL 的全局 B×B 对比矩阵与 Transitive 的 B×G×K 候选计算也不同。不得称它们为严格同参数量或同 FLOPs 实验。本阶段采用同架构消融 + 共同容量配置 + 相同步数和实测时间双坐标来报告结果。更强结论需要后续参数预算匹配和 profiler FLOPs 分析。

按实验要求，四方法统一改为 Muon 混合优化器。隐藏层 Dense kernel 使用 Muon，偏置/归一化及各输出头使用 AdamW，target/oracle teacher 仅保留其显式更新规则。actor 的 `actor_net` 全部属于隐藏层；`mean_net`/`log_std_net`/`logit_net`、critic 的最终标量层，以及 phi/psi 的最终表示投影属于输出头。这是针对当前 MLP 的明确参数分组约定，具体张量记录于 `optimizer_audit.json`。

Muon 使用作者的无偏差修正动量公式 `m = 0.95*m + 0.05*g; h = 0.05*g + 0.95*m`，对每个完整矩阵做 5 次 quintic Newton–Schulz。Flax kernel 为 `[in,out]`，形状系数为 `sqrt(max(1,out/in))`；ensemble 的 `[E,in,out]` 沿 E 分别处理，不合并成一张矩阵。NS 默认 BF16，动量与参数 FP32。Muon lr=0.02，辅助 AdamW lr=0.0003、betas=(0.9,0.95)、epsilon=1e-8，weight decay=0；这些值不是调优结果。换优化器会改变实验定义和通信成本，应重新标定，不能与旧 Adam 结果混合汇总或续用其 optimizer state。

| Profile | 隐藏层 | 全局 batch | latent | mesh | K / bridge block | G / goal block |
| --- | --- | --- | --- | --- | --- | --- |
| quality | 512×3 | 1024 | 512 | 8 data×1 model | 128 / 16 | 256 / 32 |
| throughput | 1024×8 | 起始8192，共同标定 | 1024 | 4 data×2 model | 128 / 16 | 256 / 32 |

通过 bridge 与 goal 双重分块，避免一次常驻整个 B×K×G 中间张量。矩阵乘法可并行不等于没有同步；模型维度和数据维度通信由 JAX named sharding 编译处理，每次 optimizer 更新仍依赖上一步状态。大 batch 修改训练统计特性和总样本处理次数，应单独评估，不能把吞吐改善等同于样本效率改善。

## 标定与数据

`benchmark` 按共同 batch 候选、两个环境和四方法运行同步短测，选第一个所有组合都满足各卡平均利用率阈值的候选。固定所有方法共同的 width/depth/latent/mesh/G/K；不能看任务成绩后只给某一方法加算力。默认 90% 是工程筛选门槛，并非“跑满”的定义。没有满足门槛的候选就停止；不能伪造 GPU 饱和结论。选择记录绑定 GPU UUID、源码和 requirements 的内容哈希及安装的核心软件版本，拒绝将其他机器的标定记录用作本机性能证据。

下载 OGBench 1.2.0 的两个标准 train/val NPZ 文件。训练不读取 validation 的奖励来调参；正式方法选择前锁定配置。`datasets.json` 保存来源、大小、SHA-256，`manifest.json` 保存整个离线交付包。数据集真实转移数应以读取文件为准，不虚构 replay buffer 内存量。当前实验使用固定离线数据，不新增在线采样。

## 结果要求

每个标准目标评估 50 局，每 100k 更新和最终节点保存 CPU actor 快照。完整记录每任务与平均成功率。每个任务/方法/步数报告 3 seed 均值和样本标准差；不要把 3 seed 当成强统计显著性。汇总按相同步数对齐，同时提供每个 seed 的训练秒数/GPU-hours 供按相同算力时间预算比较。报告训练时钟、编译开销边界和评估耗时；CPU 评估虽不抢 GPU，仍可能争用 CPU 与内存带宽。

最低验收证据：实际八卡 device audit、全卡 GPU CSV、配置与依赖版本、同步短测报告、24 个作业完成状态、各 checkpoint 的评估结果。开发机器没有 H100，只能给 CPU 正确性证据。缺失的性能结果保持缺失，不以理论 FLOPs 或虚拟设备测试填补。

## 来源

- [TRL 上游代码的固定基准提交](https://github.com/aoberai/trl/tree/adfec6f2493146bca268f08feaf571765534cc03)：`adfec6f2493146bca268f08feaf571765534cc03`。本仓库基于该源码快照，保留其许可及上游文件。
- [OGBench 官方项目](https://github.com/seohongpark/ogbench)；数据来源为 [Berkeley OGBench 数据站](https://rail.eecs.berkeley.edu/datasets/ogbench/)。
- [JAX 安装说明](https://docs.jax.dev/en/latest/installation.html) 与 [JAX sharding 文档](https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)。
- [Muon 作者实现与参数分组说明](https://github.com/KellerJordan/Muon)；[Optax Muon 对 Flax 矩阵方向的说明](https://github.com/google-deepmind/optax/blob/main/optax/contrib/_muon.py)。本仓库在既有依赖版本上实现作者的无动量偏差修正规则，辅助 AdamW epsilon 保留为 1e-8。
