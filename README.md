# OGBench Matrix TRL：单作业八卡实验原型

本仓库比较 TRL、CRL、双塔 TRL 和加入单侧传递一致性的双塔 TRL。每次训练由 **8 张 GPU 共同更新同一个模型**，24 个实验依次执行。目标服务器为单机 8×H100 80GB；开发阶段只验证 CPU 与八个虚拟 CPU 设备，**尚无 H100 吞吐、利用率或任务成功率结果，不保证跑满八卡，也不声称复现论文成绩**。

| 方法参数 | 实现 |
| --- | --- |
| `trl` | 保留上游 TRL critic 损失，统一使用 RPG actor |
| `crl` | 保留上游 CRL 对比损失与 actor |
| `dual` | TRL 的 critic 改为状态动作塔 × 目标塔，辅助项权重为 0 |
| `transitive` | 与 dual 同架构，添加已观测路径支持的单侧 max-product 一致性 |

实验固定为 `antmaze-large-navigate-v0`、`cube-double-play-v0`，种子 0/1/2，每次 100 万次全局更新。完整方法、假设及比较限制见 [EXPERIMENT.md](EXPERIMENT.md)。上游说明保留在 [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)，沿用 [MIT 许可](LICENSE.md)。

四种方法默认统一使用 **Muon + 辅助 AdamW**：隐藏 Dense 矩阵用 Muon；偏置、LayerNorm 和输出投影用 AdamW；target critic 与固定 oracle teacher 不参与优化器更新。双 critic 的每个 ensemble 成员分别正交化，二维 ensemble bias 不会误入 Muon。`optimizer_audit.json` 列出实际参数分组。

默认 Muon 学习率 0.02、动量 0.95、Nesterov、5 次 Newton–Schulz，辅助 AdamW 学习率 0.0003、betas=(0.9,0.95)、epsilon=1e-8，两组 weight decay 均为 0。NS 使用 BF16，参数与动量保留 FP32；可用 `--muon_ns_dtype float32` 做数值检查。这些是统一起始配置，尚未在 OGBench 调优。采用 [Muon 作者的更新规则](https://github.com/KellerJordan/Muon)，在固定 Optax 版本上提供兼容实现，无需升级依赖。

Muon 作用于跨设备的完整逻辑矩阵，JAX 负责所需通信；不能把两张卡上的矩阵碎片分别正交化。额外矩阵运算与通信可能改变吞吐，**更新到 Muon 后必须使用新的标定和训练输出目录**，旧 Adam checkpoint 不可直接续训为 Muon。保留 `--optimizer adam --adam_lr 0.0003` 用于显式对照。

## 联网服务器安装

需要 Linux x86_64、Python 3.11、兼容 CUDA 12 的 NVIDIA 驱动，以及 MuJoCo 所需的系统共享库。固定组合为 JAX 0.4.35 / jaxlib 0.4.34（CUDA extra 的版本要求）、Flax 0.10.2、Optax 0.2.4、OGBench 1.2.0。离线 wheel 包不包含 Python、驱动、glibc 或系统 EGL/OpenGL 库。只运行状态型任务且不录视频；系统环境应先具备 MuJoCo 的导入条件。

```bash
git clone https://github.com/WendyCui1/ogbench-matrix-trl.git
cd ogbench-matrix-trl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.stage_offline --bundle ./bundle --data_only
```

私有仓库需要当前用户的 GitHub 权限。代码与离线包中不保存 token、SSH 私钥或 API key。默认本地 JSON/CSV 日志，不需要 W&B。`requirements-cpu.txt` 用于开发验证；旧版 `main.py` 的可选视频/云日志依赖另列于 `requirements-legacy.txt`，新入口使用 `train.py`。

## 离线服务器准备

在可联网的机器上克隆仓库，用 Python 3.11 和较新 pip 执行：

```bash
python -m scripts.stage_offline --bundle /path/to/ogbench-bundle
```

若已有数据，用 `--source_data_dir /path/to/data` 从本地复制。脚本收集两环境的 train/val 共四个 NPZ 文件，下载 **CPython 3.11 / Linux x86_64 / CUDA 12** wheels，复制源码，并生成 `requirements-lock.txt` 和 `manifest.json`（文件大小、SHA-256）。目标系统建议 glibc ≥2.28。下载有几十 GB 级空间需求，具体由数据与 CUDA wheels 的实际清单决定；整个过程成功退出后才视为包已备齐。

将整个目录传到服务器，例如 `/srv/ogbench-bundle`，然后：

```bash
cd /srv/ogbench-bundle/source
python3.11 -m venv /srv/ogbench-bundle/venv
source /srv/ogbench-bundle/venv/bin/activate
python -m scripts.stage_offline --bundle /srv/ogbench-bundle --verify
python -m pip install --no-index --find-links /srv/ogbench-bundle/wheels \
  -r /srv/ogbench-bundle/requirements-lock.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m scripts.preflight --dataset_dir /srv/ogbench-bundle/data
```

校验码检测传输损坏；清单由准备机器生成，不是数据作者发布的真实性签名。准备时使用的 wheel 版本由 lock 固定；不要把源机器的 macOS wheels 或虚拟环境复制到 Linux。

## 标定、训练、汇总

从仓库根目录运行下列命令，把数据路径改成实际位置：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m scripts.preflight --dataset_dir ./bundle/data
python -m scripts.benchmark --dataset_dir ./bundle/data \
  --profile throughput --output_dir calibration \
  --batches 8192,16384,32768 --benchmark_steps 1000 --warmup_steps 50
python -m scripts.sweep --dataset_dir ./bundle/data \
  --profile calibration/selected.json --output_dir outputs/throughput
python -m scripts.summarize --input_dir outputs/throughput --output_dir results/throughput
```

标定对每个候选批量运行四方法×两环境，**各方法使用同一个全局批量、宽度、深度、双塔 latent 维度及 mesh**。默认大配置为 1024 宽、8 层、latent=1024、B=8192、4 data×2 model。候选只改变所有方法共同的 batch；不为某方法单独增加网络计算。每个短跑前先编译和预热，随后同步计时，且每秒采集八卡利用率、显存、功耗及温度。默认每张卡的测量期平均利用率须 ≥90%（`--min_utilization`），每张卡至少 10 个样本，runtime 还必须确认数组实际落在八张设备上。所有组合通过后，选第一个达标批量并写入 `selected.json`，绑定服务器 GPU UUID、源码哈希及依赖版本；更换服务器、代码或依赖后须重新标定。

若 OOM、缺卡、监控失败、测量太短或低利用率，结果记入 `report.json`；所有候选失败时停止，**不启动正式训练、不生成通过结论**。测量太短时增加 `--benchmark_steps`；仍低利用率时应查 CPU 数据采样、通信及计算形状，修改共同配置并重新标定。GPU utilization 表示忙碌比例，不能代替 Tensor Core/MFU 测量。`--dry_run` 只打印命令，不能当作性能验证。

质量控制配置为 512×3、latent=512、全局 B=1024、8 data×1 model。它只借用常见论文规模，仍是统一 actor/设置下的新实验，不承诺高利用率：

```bash
python -m scripts.sweep --dataset_dir ./bundle/data --profile quality --output_dir outputs/quality
python -m scripts.summarize --input_dir outputs/quality --output_dir results/quality
```

两个 profile 必须分别汇总，不能把大网络方法与小网络基线当成公平对比。固定隐藏层宽度也不意味着参数量、FLOPs 严格相等；单塔与双塔的架构不同，需要同时报告学习曲线与实测训练时间。

当前初始化先在单张设备创建参数与 optimizer，再分配到八卡。因此模型初始化状态仍须放得进一张 80GB 卡；4×2 mesh 不是任意超大模型都能启动的保证。增加 width/depth 前应重新做初始化及显存检查。

## 运行与恢复

`sweep` 是一个串行队列，每个 `train.py` 进程使用全部八卡；不要再包 `torchrun`、`mpirun`，也不要同时开八个独立训练进程。每个作业存储参数配置、`metrics.jsonl`、`device_audit.json`、原子 checkpoint、GPU CSV 和日志。评估从 actor 快照启动 CPU 子进程，不占用训练 GPU；每 10 万步、每个标准目标 50 局。末尾会等待排队评估完成，才写成功标记并开始下一个作业。

中断后重新运行原 `scripts.sweep` 命令：完成且评估齐全的作业跳过，其余存在 checkpoint 的作业用 `--resume` 接着训练。`queue_status.json` 显示队列状态，配置不一致会拒绝复用输出目录。若中断发生在第一个 checkpoint 前，没有可恢复的训练状态，应保留失败日志并为该实验选择新的输出目录。失败的评估或监控不会被当作成功。

队列仅跳过同时具有 `supervisor_success.json` 的作业；该记录在 runtime 完成、八设备审计和监控均通过后写入。若训练已经结束但监控或审计失败，重新运行会明确停止，而不会静默跳过；应检查失败证据并换新输出目录重新验证。

汇总产生 `learning_curves.csv`、`summary.csv` 和 `report.json`，报告各 seed 的成功率、步数、训练秒数及 8×训练秒数换算的 GPU-hours。优化器及超参数哈希写入 CSV，具体设置写入 report；Adam/Muon 或不同优化器设置分别统计。均值和样本标准差只使用训练、评估和配置记录齐全的 seed，缺失 seed 保持可见；这些时间包括数据采样和循环开销，不包含初始编译或末尾评估排空，**不是已测 FLOPs**。

## 本地正确性验证

```bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements-cpu.txt
XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu \
  python -m pytest -q
python -m scripts.sweep --profile throughput --dataset_dir /placeholder/data --dry_run
```

虚拟设备测试检验分片、同步更新、checkpoint 和数值一致性，不代表八卡 H100 性能。`--allow_cpu` 仅用于这些 smoke tests，不能生成已通过 H100 标定的 `selected.json`。具体开发验证范围见 [docs/VALIDATION.md](docs/VALIDATION.md)。实验尚无任务成绩，任何算法优越性结论均需服务器正式实验支持。
