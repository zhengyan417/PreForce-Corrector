# PreForce · 预测力觉修正器

本仓库用于代码阅读、同步和协作维护。核心代码是 **PreForce 预测力觉修正器（C-v2）**和**预测式残差强化学习（TD3+BC+Anchor）**；同时保留基于 Dexmal OpenDM 的 Marvin 插栓 SFT 基线。

## 仓库里有什么

| 代码 | 路径 | 用途 |
| --- | --- | --- |
| 预测力觉修正器（C-v2） | [`preforce/corrector/`](preforce/corrector/) | 用参考动作预测预期腕部力与力矩，编码白化后的预测误差；按反馈质量门控，输出有界关节修正，不改动夹爪目标。包含监督训练和评估入口。 |
| 预测式残差 RL | [`preforce/RL/RL-v1/peg_rl/`](preforce/RL/RL-v1/peg_rl/) | 预测式 Actor、双 Critic、TD3+BC+Anchor、回放校验、Critic 预热和续训。目录名 `RL-v1` 是历史命名，主入口使用预测式 RL，不是独立 RL 对照。 |
| RL 推理接口 | [`preforce/script/dm05_inference/`](preforce/script/dm05_inference/) | 残差 Actor、因果腕力窗口与观测张量接口，不包含真机传输层。 |
| CPU 回归测试与示例 | [`preforce/tests/`](preforce/tests/)、[`preforce/corrector/tests/`](preforce/corrector/tests/)、[`preforce/examples/rl_cpu.py`](preforce/examples/rl_cpu.py) | 用合成数据检查因果性、缺失或过期腕力回退、残差边界，以及监督训练和 RL 更新。 |
| Marvin 插栓 SFT 基线 | [`opendm/`](opendm/)、[`registry/`](registry/)、[`scripts/train_dm05.sbatch`](scripts/train_dm05.sbatch) | OpenDM 模型和训练入口、插栓数据注册、Slurm 训练模板。 |

## 从哪里开始

- **跑力觉修正或 RL**：见 [PreForce 使用说明](preforce/README.md)，包含 CPU 示例、监督训练和 RL 回放训练入口。
- **跑 Marvin SFT 基线**：见[基线训练指南](docs/training.md)。
- **协作维护**：可提 Issue 或 Pull Request，见[贡献指南](CONTRIBUTING.md)。GitHub Actions 会运行 CPU 回归测试。

仓库不包含训练数据、模型权重、检查点、内部实验记录、集群配置或真机部署环境。CPU 测试不等于复现论文实验或通过真机验收。

OpenDM 来自 [Dexmal OpenDM](https://github.com/dexmal/opendm)，保留其 [Apache 2.0 许可证](opendm/LICENSE)；数据和模型权重请遵守各自的授权条款。
