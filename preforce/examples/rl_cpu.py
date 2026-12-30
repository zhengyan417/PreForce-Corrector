"""Predictive replay and delayed actor updates on synthetic CPU inputs."""

from math import isfinite

import torch

from RL.peg_rl.predictive_learner import PredictiveTD3BC
from script.dm05_inference.actor import JOINTS
from script.dm05_inference.predictive import FIELDS, tensor_batch


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    row = {name: torch.zeros(shape).tolist() for name, shape in FIELDS.items()}
    row['force_valid'] = torch.ones(FIELDS['force_valid'], dtype=torch.bool).tolist()
    row['force_dt'] = (torch.arange(-39, 1) * .005).tolist()
    obs = tensor_batch([row, row])
    next_obs = {key: value.clone() for key, value in obs.items()}
    config = dict(hidden_size=8, fps=50, execute_k=25, history_points=40,
                  force_period_s=.005, joint_indices=list(JOINTS),
                  force_mean=[0.] * 12, force_scale=[1.] * 12,
                  residual_limit_rad=[.01] * 14)
    learner = PredictiveTD3BC(config, [.035] * 14, critic_width=8)
    command = torch.zeros(2, 14)
    reward = torch.tensor([1., 0.])
    bootstrap = torch.tensor([False, True])
    for _ in range(4):
        metrics = learner.step(obs, command, reward, bootstrap, next_obs, update_actor=True)
    assert learner.updates == 4 and learner.actor_updates == 2
    assert all(map(isfinite, metrics.values()))
    print(f'Critic updates: {learner.updates}; actor updates: {learner.actor_updates}; {metrics}')


if __name__ == '__main__':
    main()
