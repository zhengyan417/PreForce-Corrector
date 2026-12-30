# 贡献指南

请先在 GitHub Issues 说明问题或建议；修复通过分支和 Pull Request 提交。PR 请列出修改内容、验证命令和已知限制。没有写权限的贡献者可以从 fork 发起 PR。

## PreForce 回归测试

力觉修正器和预测式 RL 的 CPU 测试从 `preforce/` 运行，见[安装与测试命令](preforce/README.md#cpu-verification)。

## OpenDM 基线回归测试

在 Python 3.12 环境和仓库根目录运行（Linux；Windows PowerShell 可用 `$env:PYTHONPATH = "$PWD/opendm"` 设置环境变量）：

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tests/requirements-cpu.txt
PYTHONPATH="$PWD/opendm" python -m pytest -q tests opendm/tests
bash -n scripts/train_dm05.sbatch
```

这些测试使用合成输入，不加载权重、机器人数据，也不启动机器人。完整训练环境依赖见[训练指南](docs/training.md)。不要提交数据、检查点、日志、内部地址或访问凭据；提交训练脚本时，单次 Slurm 作业不得超过 72 小时。
