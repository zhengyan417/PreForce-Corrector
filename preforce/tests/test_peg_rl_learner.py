from copy import deepcopy

import pytest
import torch

from RL.peg_rl.learner import (
    JOINT_INDICES,
    PegObservation,
    ReplayBuffer,
    ReplayTransition,
    TD3BCConfig,
    TD3BCLearner,
)


def observation() -> PegObservation:
    return PegObservation(
        torch.zeros(1024),
        torch.zeros(14),
        torch.zeros(12),
        torch.linspace(-0.5, 0.5, 16),
    )


def learner(projector=None) -> TD3BCLearner:
    return TD3BCLearner(
        [0.1] * 14,
        command_projector=projector,
        config=TD3BCConfig(hidden_dim=16, policy_delay=2, target_noise=0),
    )


def test_zero_residual_preserves_baseline_and_projected_action_preserves_grippers():
    joint_indices = list(JOINT_INDICES)

    def scale(obs, proposed):
        base = obs.base_target[..., joint_indices]
        return base + (proposed - base) * 0.25

    policy = learner(scale)
    obs = observation()
    assert torch.equal(policy.act(obs), obs.base_target)
    with torch.no_grad():
        policy.actor[-1].bias.fill_(10)
    command = policy.act(obs)
    torch.testing.assert_close(command[joint_indices], obs.base_target[joint_indices] + 0.025)
    assert torch.equal(command[[7, 15]], obs.base_target[[7, 15]])


def test_replay_uses_applied_targets_and_excludes_truncated_successor():
    projected_tokens = []

    def track_projection(obs, proposed):
        projected_tokens.append(obs.token[:, 0].clone())
        return proposed

    policy = learner(track_projection)
    obs = observation()
    truncated = observation()
    truncated.token[0] = 99
    eligible = observation()
    eligible.token[0] = 12
    actual = obs.base_target + 0.02
    replay = ReplayBuffer(4, seed=1)
    replay.add(ReplayTransition(obs, actual, 0.75, truncated, False))
    replay.add(ReplayTransition(obs, actual, 1.0, eligible, True))
    actual.fill_(0)
    captured = []
    policy.critic1.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    batch = replay.sample(2)
    bounded = ~batch.bootstrap
    assert policy._target_values(batch)[bounded].item() == 0.75
    assert all(tokens.tolist() == [12] for tokens in projected_tokens)
    projected_tokens.clear()
    metrics = policy.train_batch(batch)
    expected = (obs.base_target + 0.02)[list(JOINT_INDICES)].expand(2, -1)
    torch.testing.assert_close(captured[0][:, -14:], expected)
    assert [tokens.tolist() for tokens in projected_tokens] == [[12]]
    assert 'actor_loss' not in metrics


def test_delayed_actor_update_and_learner_checkpoint_round_trip():
    policy = learner()
    obs = observation()
    actual = obs.base_target.clone()
    actual[list(JOINT_INDICES)] += 0.02
    replay = ReplayBuffer(1)
    replay.add(ReplayTransition(obs, actual, 1.0, None, False, bc_weight=1))
    batch = replay.sample(1)
    first = policy.train_batch(batch)
    assert 'actor_loss' not in first
    second = policy.train_batch(batch)
    assert second['bc_loss'] == pytest.approx(0.04)
    assert not torch.equal(policy.act(obs), obs.base_target)
    restored = learner()
    restored.load_state_dict(deepcopy(policy.state_dict()))
    torch.testing.assert_close(restored.act(obs), policy.act(obs))
    assert restored.updates == 2
    assert restored.train_batch(batch) == policy.train_batch(batch)


def test_replay_rejects_bootstrapping_without_next_observation():
    obs = observation()
    with pytest.raises(ValueError, match='next observation'):
        ReplayBuffer(1).add(ReplayTransition(obs, obs.base_target, 0, None, True))


def test_projector_must_respect_residual_bounds():
    policy = learner(lambda _, proposed: proposed + 0.2)
    with pytest.raises(ValueError, match='residual limits'):
        policy.act(observation())



def test_critic_warmup_preserves_force_corrected_reference():
    policy = learner()
    obs = observation()
    replay = ReplayBuffer(2)
    replay.add(ReplayTransition(obs, obs.base_target, 1, None, False))
    before = deepcopy(policy.critic1.state_dict())
    for _ in range(2):
        assert 'actor_loss' not in policy.train_batch(replay.sample(1), update_actor=False)
    assert torch.equal(policy.act(obs), obs.base_target)
    assert any(not torch.equal(x, before[k]) for k, x in policy.critic1.state_dict().items())
