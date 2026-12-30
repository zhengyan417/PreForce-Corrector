# PreForce: force correction and residual RL

This directory contains the predictive force-surprise corrector and the predictive residual TD3+BC+Anchor learner. It does not redistribute the base policy, demonstration data, experiment logs, weights, robot transport, or real-robot configuration.

| Method component | Implementation |
| --- | --- |
| Supervised force corrector (C-v2) | [`corrector/model_surprise.py`](corrector/model_surprise.py) implements the cached plan encoder, expected wrench and variance, whitened innovation, causal GRU, reliability gate and bounded joint residual. Future wrench is used only by the training loss. |
| Supervised training and evaluation | [`corrector/train_surprise.py`](corrector/train_surprise.py), [`corrector/data_surprise.py`](corrector/data_surprise.py), [`corrector/evaluate_surprise.py`](corrector/evaluate_surprise.py) and the [training recipe](corrector/config_surprise_v1.json). The internal architecture string `predictive_force_surprise_v1` identifies the checkpoint format; it is not the raw-wrench C-v1 baseline. |
| Predictive residual RL | [`script/dm05_inference/actor.py`](script/dm05_inference/actor.py), [`RL/RL-v1/peg_rl/predictive_actor.py`](RL/RL-v1/peg_rl/predictive_actor.py) and [`RL/RL-v1/peg_rl/predictive_learner.py`](RL/RL-v1/peg_rl/predictive_learner.py): supervised encoder initialization, frozen encoders, stop-gradient twin critics, delayed actor updates and Polyak targets. |
| Outcome-labelled point replay | [`RL/RL-v1/peg_rl/predictive_train.py`](RL/RL-v1/peg_rl/predictive_train.py) and [`RL/RL-v1/peg_rl/train_journal.py`](RL/RL-v1/peg_rl/train_journal.py): journal validation, replay sampling, critic warmup, joint training and resume. The directory name `RL-v1` is historical; the entry point here is the **predictive** learner, not an independent RL baseline. |

## CPU verification

Run from this directory (`cd preforce` from the repository root) in Python 3.12. This neither downloads a model nor connects to a robot.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m examples.rl_cpu
```

The tests cover causal inputs, missing/stale wrench fallback, correction bounds and unchanged grippers, plus the Bellman target, policy delay, BC, anchor, and replay semantics. They do not measure benchmark success rates, real-robot safety or end-to-end rollout latency.

## Training entry points

### Supervised corrector

`python -m corrector.train_surprise --help` describes the input and checkpoint options. Training consumes a prepared cache with `config.json`, an episode-disjoint `manifest.json`, and hashed NPZ episode and reference records. `corrector.legacy_data.verify_data` defines the cache contract. For each query, the cache must represent 16-D reference actions and proprioception, 12-D wrench (two 6-axis wrists), sample times and validity, and demonstrated commands. The training recipe in `corrector/config_surprise_v1.json` is merged with the cache configuration (including force normalization and residual limits); it is not itself a dataset manifest.

The exported trainer retains the formal device and batch checks: eight H800 GPUs with a per-device batch of 48; CPU optimizer execution only accepts synthetic fixtures. On an existing allocation with a prepared cache:

```bash
torchrun --nproc_per_node=8 --module corrector.train_surprise \
  --data /path/to/verified-cache --config corrector/config_surprise_v1.json \
  --output /path/to/new-output --device cuda --seed 7
```

`python -m corrector.evaluate_surprise --help` exposes the held-out evaluation utility. The source does not supply the original experimental inputs.

### RL training

Run `python -m RL.peg_rl.train_journal --help`. Set `DM05_RL_VLA_CHECKPOINT` and `DM05_RL_CONTEXT_CHECKPOINT` to your own matched artifacts; optionally set `DM05_RL_VISION_ENGINE` for the fast backend. The VLA directory must contain `model.safetensors`, `config.json` and `norm_stats.json`. The supervised initializer and replay must correspond to this exact runtime. A 14-element JSON array gives per-joint residual caps. A rollout adapter outside this directory supplies the versioned journal, including outcome labels, issued/applied actions, plan, timestamped force and masks, and the critic's optional backbone/context features (the implemented tensor contract requires the declared feature fields).

1. Run with `--critic-only --predictive-init /path/to/supervised.pt` and a new `--output` to warm up the critics.
2. Run with `--resume /path/to/warmup.pt` and a different `--output` for joint updates.

Keep the default requirement for applied-action evidence when available. `--allow-command-evidence` admits software-issued commands instead; those are not proof that the hardware applied them.

The numeric adapter and learner are included; the asynchronous live controller and robot-specific transport are outside this directory. Do not treat this code as an end-to-end hardware or benchmark reproduction kit.
