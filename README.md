# DM05 · Marvin 插栓训练

基于 Dexmal OpenDM 的 Marvin 插栓监督微调（SFT）项目。这是供阅读和协作维护的公开版本，不是官方 OpenDM 仓库，也不包含真机部署环境。

| 路径 | 用途 |
| --- | --- |
| [`opendm/`](opendm/) | OpenDM 训练和推理运行时、模型实现与回归测试 |
| [`opendm/opendm/dm05/marvin.py`](opendm/opendm/dm05/marvin.py) | Marvin 实验参数 |
| [`registry/peg_in_hole_registry.py`](registry/peg_in_hole_registry.py) | 插栓数据注册 |
| [`scripts/train_dm05.sbatch`](scripts/train_dm05.sbatch) | 可移植的单节点 Slurm 训练模板 |

## 从哪里开始

- **阅读代码或准备训练**：见[训练指南](docs/training.md)，包含安装、数据目录和启动命令。
- **提交修复**：见[贡献指南](CONTRIBUTING.md)。GitHub Actions 运行无需 GPU 或数据集的回归测试。

不随仓库发布训练数据、模型权重、检查点、内部实验记录、集群配置、第三方部署副本和真机控制流程。部分 OpenDM 上游演示需要从上游单独取得示例资产及评测依赖。本仓库的 CPU 测试不代表已完成 GPU 训练或通过真机验收。

OpenDM 来自 [Dexmal OpenDM](https://github.com/dexmal/opendm)，保留其 [Apache 2.0 许可证](opendm/LICENSE)；数据和模型权重如需另行获取，请遵守各自的授权条款。
