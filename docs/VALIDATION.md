# 开发验证记录

2026-11-30，macOS ARM64，Python 3.11.18，JAX 0.4.35 / jaxlib 0.4.34。开发设备没有 NVIDIA GPU。

已完成的验证：

- `python -m pytest -q`：68 项测试通过，覆盖 max-product 分块数值、目标停止梯度、时序掩码、零权重消融、实际 Matrix TRL 单设备/八虚拟设备的 Muon 更新一致性、优化器与 RNG 恢复、异步评估恢复及实验脚本。Muon 数值测试使用独立谱分解参考，检查矩阵方向、ensemble 隔离、动量、输出分组、冻结 target 和非零 weight decay。
- 初版 Adam 实现曾以真实 OGBench 环境随机动作生成的小型数据，完成两环境 × 四方法 × 三 seed 的 24 个微型作业。每个作业使用八个虚拟 CPU 设备、4×2 mesh、两次全局更新、每个标准目标一局评估。全部状态为 complete，全部评估排空，汇总产生 24 条记录且无缺项；重跑队列正确跳过全部 24 个作业。这是初版流程验证，不是 Muon 训练结果。
- Muon 版本在两个环境分别完成 Transitive 的三步训练，再从 checkpoint 续训到第四步，并再次恢复已完成检查点。评估步数均为 `[3, 4]`，无重复记录，optimizer audit 确认隐藏矩阵实际进入 Muon。汇总保留优化器及超参数哈希，不混算 Adam/Muon 或不同 Muon 学习率的种子。
- 本地数据和源码暂存、SHA-256 manifest 生成与校验通过；重复暂存到仓库内 `bundle/source` 不会复制自身。Linux x86_64 / CPython 3.11 / manylinux 2.28 的 binary-only CUDA 依赖解析成功，共 74 个包。CPU 环境 `pip check` 无依赖冲突。
- Muon 四方法 × 两环境的 CPU 微型 benchmark 全部执行（每组 3 次更新），标定器按预期拒绝 CPU 证据，没有生成 H100 `selected.json`。监督验证记录、未完成种子排除、离线包自递归均有专门回归测试。

这些微型作业仅检验训练、环境、评估和恢复接口，使用的是人工生成的小数据，**不是官方离线数据上的学习实验，不能据此报告成功率或算法效果**。

未执行的验证：H100 CUDA 编译、八卡 NCCL 通信、真实 GPU 利用率/显存/吞吐、官方大数据训练，以及完整 CUDA wheel 包的下载和 Linux 离线安装。交付的 `scripts.preflight`、`scripts.benchmark`、`scripts.stage_offline` 用于在目标环境完成这些检查。尤其不能把八虚拟 CPU 设备的正确性测试称为八 H100 性能验证。

当前初始化先在默认设备构造参数和优化器状态，再分片到八卡；默认模型规模可在单卡显存预算内设置，但本入口尚不支持初始化总状态已经超过单卡容量的模型。
