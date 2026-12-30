"""Numerical acceptance tests for DM05 training recipe Algorithm 1 (lines 1, 14-19)."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from RL.peg_rl.predictive_actor import JOINTS
from RL.peg_rl.predictive_learner import PredictiveTD3BC


class ProbeQ(nn.Module):
    """A constant but trainable Q, with a record of the actions it evaluated."""

    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value, dtype=torch.float32))
        self.actions = []

    def forward(self, obs, encoded, action):
        self.actions.append(action.detach().clone())
        return self.value.expand(len(action))


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def make_case(**kwargs):
    limits = torch.linspace(.004, .01, 14)
    cfg = dict(hidden_size=8, fps=50, execute_k=25, history_points=40, force_period_s=.005,
               joint_indices=list(JOINTS), force_mean=[0.] * 12, force_scale=[1.] * 12,
               residual_limit_rad=limits.tolist())
    learner = PredictiveTD3BC(cfg, [.035] * 14, critic_width=8, **kwargs)
    # Work on a deterministic limit-aware batch, independent of GPU and ROS.
    obs = dict(state=torch.zeros(2, 16), query_state=torch.zeros(2, 16),
               base_target=torch.zeros(2, 16), previous_target=torch.zeros(2, 16),
               plan_reference=torch.zeros(2, 25, 16), execution_age=torch.zeros(2),
               token=torch.zeros(2, 1024), fk=torch.zeros(2, 14), wrench=torch.zeros(2, 12),
               force=torch.ones(2, 40, 12), force_valid=torch.ones(2, 40, 12, dtype=torch.bool),
               force_dt=torch.arange(-39, 1).expand(2, -1) * .005)
    return learner, obs, limits


def probe_critics(learner, online=(3., 7.), targets=(5., 2.)):
    learner.qs = nn.ModuleList(ProbeQ(v) for v in online)
    learner.targets = nn.ModuleList(ProbeQ(v) for v in targets).requires_grad_(False)
    learner.critic_opt = torch.optim.SGD(learner.qs.parameters(), lr=learner.config['critic_lr'])


@torch.no_grad()
def constant_delta_head(actor, bias):
    for head in (actor.action_head, actor.gate_head):
        for p in head.parameters():
            p.zero_()
    actor.action_head[-1].bias.fill_(bias)


def second_step(learner, obs, command):
    learner.updates = 1
    return learner.step(obs, command, torch.zeros(2), torch.zeros(2, dtype=torch.bool), obs, update_actor=True)


def test_pdf_double_q_bellman_target_terminal_mask_and_behavior_action():
    learner, obs, _ = make_case(gamma=.9)
    probe_critics(learner)
    successor = obs | {'force_dt': obs['force_dt'].clone()}
    successor['force_dt'][1] = 1.  # Terminal successor must never go through encode().
    action = torch.stack((torch.full((14,), .002), torch.full((14,), -.003)))
    reward = torch.tensor([.25, -1.])
    mask = torch.tensor([True, False])
    metrics = learner.step(obs, action, reward, mask, successor, update_actor=True)
    target = torch.tensor([.25 + .9 * 2., -1.])
    assert metrics['target_q'] == pytest.approx(target.mean().item())
    assert metrics['critic_loss'] == pytest.approx(sum((target - v).square().mean().item() for v in (3., 7.)))
    for q in learner.qs:
        torch.testing.assert_close(q.actions[0], action)
    assert all(q.actions[0].shape == (1, 14) for q in learner.targets)


def test_delayed_actor_and_polyak_with_resume_preserve_update_phase():
    learner, obs, limits = make_case(tau=.2)
    probe_critics(learner)
    constant_delta_head(learner.actor, .5)
    before_actor = deepcopy(learner.actor.state_dict())
    before_targets = [q.value.detach().clone() for q in learner.targets]
    before_target_actor = deepcopy(learner.target_actor.state_dict())
    before_anchor = deepcopy(learner.anchor.state_dict())
    args = (obs, limits.expand(2, -1) * .4, torch.ones(2), torch.zeros(2, dtype=torch.bool), obs)
    assert 'actor_loss' not in learner.step(*args, update_actor=True)
    assert learner.updates == 1 and learner.actor_updates == 0
    for q, previous in zip(learner.targets, before_targets, strict=True):
        torch.testing.assert_close(q.value, previous, atol=0, rtol=0)
    for current, previous in ((learner.actor, before_actor), (learner.target_actor, before_target_actor)):
        for key, value in current.state_dict().items():
            torch.testing.assert_close(value, previous[key], atol=0, rtol=0)

    restored, _, _ = make_case(tau=.2)
    probe_critics(restored)
    restored.load_state_dict(learner.state_dict())
    assert 'actor_loss' in restored.step(*args, update_actor=True)
    assert restored.updates == 2 and restored.actor_updates == 1
    assert not torch.equal(restored.actor.action_head[-1].bias, before_actor['action_head.2.bias'])
    for q, online, previous in zip(restored.targets, restored.qs, before_targets, strict=True):
        torch.testing.assert_close(q.value, previous.lerp(online.value.detach(), .2))
    for key, value in restored.target_actor.named_parameters():
        online = dict(restored.actor.named_parameters())[key]
        expected = before_target_actor[key].lerp(online.detach(), .2) if online.requires_grad else before_target_actor[key]
        torch.testing.assert_close(value, expected)
    for key, value in restored.anchor.state_dict().items():
        torch.testing.assert_close(value, before_anchor[key], atol=0, rtol=0)
    assert all(p.grad is None for p in restored.actor.force_cell.parameters())


def test_target_action_respects_slew_when_envelopes_intersect(monkeypatch):
    learner, obs, limits = make_case(target_noise=.2, target_noise_clip=.5)
    probe_critics(learner)
    constant_delta_head(learner.target_actor, 0.)
    sign = torch.tensor([1., -1.])[:, None]
    obs['previous_target'][:, list(JOINTS)] = -sign * (.035 - .05 * limits)
    monkeypatch.setattr(torch, 'randn_like', lambda x: (20. * sign).expand_as(x))
    learner.step(obs, torch.zeros(2, 14), torch.zeros(2), torch.ones(2, dtype=torch.bool), obs, update_actor=True)
    for target in learner.targets:
        torch.testing.assert_close(target.actions[0], sign * .05 * limits, atol=1e-8, rtol=1e-5)


def test_pdf_target_smoothing_adds_clipped_noise_after_actor(monkeypatch):
    learner, obs, limits = make_case(target_noise=.2, target_noise_clip=.5)
    probe_critics(learner)
    constant_delta_head(learner.target_actor, 2.)
    ref = torch.full((2, 14), .1)
    obs['base_target'][:, list(JOINTS)] = ref
    obs['previous_target'][:, list(JOINTS)] = ref
    with torch.no_grad():
        predicted = learner.target_actor(obs)
    sign = torch.tensor([1., -1.])[:, None]
    monkeypatch.setattr(torch, 'randn_like', lambda x: (10. * sign).expand_as(x))
    learner.step(obs, torch.zeros(2, 14), torch.zeros(2), torch.ones(2, dtype=torch.bool), obs, update_actor=True)
    # Existing recipe settings are expressed in units of each joint's residual cap.
    expected = (predicted + sign * .5 * limits).clamp(ref - limits, ref + limits)
    torch.testing.assert_close(learner.targets[0].actions[0], expected)


def test_pdf_actor_q_uses_fixed_lambda_without_magnitude_normalization():
    learner, obs, limits = make_case(q_weight=2.5, bc_weight=0., anchor_weight=0.)
    probe_critics(learner)
    metrics = second_step(learner, obs, limits.expand(2, -1) * .2)
    assert metrics['actor_loss'] == pytest.approx(-2.5 * learner.qs[0].value.item())


def test_pdf_bc_normalizes_by_each_axis_limit_then_sums_squared_components():
    learner, obs, limits = make_case()
    probe_critics(learner)
    constant_delta_head(learner.actor, 0.)
    behavior = torch.tensor([.25, -.5])[:, None] * limits
    metrics = second_step(learner, obs, behavior)
    assert metrics['bc_loss'] == pytest.approx(14 * (.25**2 + .5**2) / 2)


def test_pdf_anchor_uses_squared_norm_of_delta_minus_frozen_delta0():
    learner, obs, limits = make_case()
    probe_critics(learner)
    constant_delta_head(learner.actor, .9)
    constant_delta_head(learner.anchor, -.4)
    # The slew projection would collapse both distinct residual proposals to the same action.
    obs['previous_target'][:, list(JOINTS)] = .07
    with torch.no_grad():
        actor_action = learner.actor(obs)
        expected = ((actor_action - learner.anchor(obs)) / limits).square().sum(-1).mean().item()
    assert expected > 0
    metrics = second_step(learner, obs, torch.zeros(2, 14))
    assert metrics['anchor_loss'] == pytest.approx(expected)
    torch.testing.assert_close(learner.qs[0].actions[-1], actor_action)


def test_pdf_bc_expectation_uses_all_minibatch_behavior_actions():
    learner, obs, limits = make_case()
    probe_critics(learner)
    # The replay commands were admitted by provenance validation. Even a behavior
    # action outside the Actor's residual envelope belongs in the minibatch mean.
    behavior = torch.tensor([.25, 2.])[:, None] * limits
    metrics = second_step(learner, obs, behavior)
    assert metrics['bc_loss'] == pytest.approx(14 * (.25**2 + 2.**2) / 2)


def test_pdf_zero_residual_initial_actor_target_and_anchor():
    learner, obs, _ = make_case()
    obs['base_target'][:, list(JOINTS)] = .1
    ref = obs['base_target'][:, list(JOINTS)]
    for model in (learner.actor, learner.target_actor, learner.anchor):
        torch.testing.assert_close(model(obs), ref, atol=0, rtol=0)
    constant_delta_head(learner.actor, 1.)
    weights = deepcopy(learner.actor.state_dict())
    width = learner.actor.config['hidden_size'] * 3
    for key in ('gate_head.weight', 'action_head.0.weight'):
        weights[key] = torch.cat((weights[key][:, :width], weights[key][:, width + obs['token'].shape[-1]:]), -1)
    learner.init_supervised(dict(architecture='predictive_force_surprise_v1', use_force=True, model=weights))
    with torch.no_grad():
        residuals = [actor(obs) - obs['base_target'][:, list(JOINTS)]
                     for actor in (learner.actor, learner.target_actor, learner.anchor)]
    for residual in residuals:
        torch.testing.assert_close(residual, torch.zeros_like(residual), atol=0, rtol=0)


def test_target_residual_is_bounded_even_when_slew_intersection_is_empty():
    learner, obs, limits = make_case(target_noise=0.)
    probe_critics(learner)
    ref = obs['base_target'][:, list(JOINTS)]
    sign = torch.tensor([1., -1.])[:, None]
    obs['previous_target'][:, list(JOINTS)] = sign * .07
    learner.step(obs, torch.zeros(2, 14), torch.zeros(2), torch.ones(2, dtype=torch.bool), obs, update_actor=True)
    for target in learner.targets:
        torch.testing.assert_close(target.actions[0], ref + sign * limits)


def test_critic_only_does_not_update_targets_even_on_delayed_step():
    learner, obs, _ = make_case(tau=.2)
    probe_critics(learner)
    before = [q.value.detach().clone() for q in learner.targets]
    args = (obs, torch.zeros(2, 14), torch.ones(2), torch.zeros(2, dtype=torch.bool), obs)
    for _ in range(2):
        assert 'actor_loss' not in learner.step(*args, update_actor=False)
    assert learner.updates == 2 and learner.actor_updates == 0
    for target, original in zip(learner.targets, before, strict=True):
        torch.testing.assert_close(target.value, original, atol=0, rtol=0)
