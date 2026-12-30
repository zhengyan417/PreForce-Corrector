# Marvin 插栓训练

## 环境和输入

1. 在 Linux/CUDA 环境中安装训练依赖。在仓库根目录执行 `python -m pip install -e ./opendm`；PyTorch/CUDA 安装说明见 [OpenDM 环境文档](../opendm/README.zh-CN.md#本地安装)。
2. 准备可用于训练的 DM0.5 基础权重，把模型目录设为 `MODEL_DIR`。目录应包含 `config.json`。
3. 把已获授权的数据整理为 [OpenDM JSONL 格式](../opendm/docs/zh/data.md)。`DM05_DATA_ROOT/train/` 存放每个 episode 的 JSONL 文件；媒体路径相对于 `DM05_MEDIA_ROOT`（未设置时与 `DM05_DATA_ROOT` 相同）。注册名为 `peg_in_hole`，预期 50 Hz，三路图像依次为头部、左腕、右腕；关节与夹爪状态为每侧七个关节加一个夹爪，左侧在前。采样率、字段和状态顺序须与实际数据一致。

## 本地启动

从仓库根目录进入 `opendm/`，用绝对路径填写数据和模型目录，再按显存调整批大小：

```bash
cd opendm
export DM05_DATA_ROOT=/path/to/peg_in_hole
export MODEL_DIR=/path/to/base-model
export OPENDM_DATA_PATH="$PWD/../registry"
bash script/dm05_launcher.sh --exp playground/dm05_marvin_sft.py \
  --nproc_per_node 1 --task train \
  --data-config.dataset-name peg_in_hole \
  --model-config.model-name-or-path "$MODEL_DIR" \
  --trainer-config.per-device-train-batch-size 1
```

## Slurm

在仓库根目录执行。先在计算节点可用的环境中安装依赖；分区、GPU 型号和挂载按所在集群配置。模板默认使用 8 张 GPU、每卡批大小 6；可用 `DM05_BATCH_SIZE_PER_DEVICE` 调整。单次作业（包括失败重提和断点续训）最多 72 小时。提交时显式设置时限，检查包装命令和 `SBATCH_TIMELIMIT` 不会覆盖该值，提交后核对实际 `TimeLimit`。

```bash
export DM05_DATA_ROOT=/path/to/peg_in_hole
job_id=$(sbatch --parsable --time=3-00:00:00 scripts/train_dm05.sbatch /path/to/base-model peg-sft)
scontrol show job "${job_id%%;*}" | grep TimeLimit
```

该模板不依赖特定容器或集群路径，未在目标 Slurm 集群实际提交测试。
