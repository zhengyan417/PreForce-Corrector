from dataclasses import replace

import pytest
import torch

from RL.peg_rl.learner import JOINT_INDICES, ReplayBuffer
from RL.peg_rl.rollout import (
    AppliedCommand,
    RolloutDecision,
    TransitionOutcome,
    build_transition,
    force_reference,
)


JOINTS = list(JOINT_INDICES)
GRIPPERS = [7, 15]


def decision(decision_id='first', observed_ns=100):
    sft = torch.arange(16, dtype=torch.float32) / 20
    force = torch.full((14,), 0.01)
    requested = force_reference(sft, force)
    requested[JOINTS] += 0.03
    return RolloutDecision.from_reference(
        episode_id='episode',
        decision_id=decision_id,
        observed_ns=observed_ns,
        token=torch.zeros(1024),
        fk=torch.zeros(14),
        wrench=torch.zeros(12),
        sft_target=sft,
        force_joint_delta=force,
        requested_target=requested,
    )


def acknowledged(row, authority='policy'):
    return AppliedCommand(
        row.episode_id,
        row.decision_id,
        row.observed_ns + 1,
        row.requested_target[JOINTS].clone(),
        row.requested_target[GRIPPERS].clone(),
        authority,
    )


def outcome(row, kind='continue', boundary_ns=200, reward=0.0, bc_confirmed=False):
    return TransitionOutcome(row.episode_id, row.decision_id, boundary_ns, kind, reward, bc_confirmed)


def test_reference_and_replay_use_actual_post_mux_joints():
    row = decision()
    accepted = acknowledged(row)
    accepted.joints[0] += 1e-6
    successor = decision('second', 200)
    transition = build_transition(row, accepted, outcome(row), successor=successor)
    torch.testing.assert_close(transition.observation.base_target[JOINTS], row.requested_target[JOINTS] - 0.03)
    assert torch.equal(transition.applied_target[JOINTS], accepted.joints)
    assert torch.equal(transition.applied_target[GRIPPERS], row.observation.base_target[GRIPPERS])
    assert transition.applied_target[0] != row.requested_target[0]
    replay = ReplayBuffer(1)
    replay.add(transition)
    assert replay.sample(1).bootstrap.item()


def test_takeover_is_terminal_and_excludes_unconfirmed_human_bcs():
    prior = decision()
    corrected = decision('followup', 200)
    with pytest.raises(ValueError, match='cannot carry a successor'):
        build_transition(prior, acknowledged(prior), outcome(prior, 'intervention'), successor=corrected)
    old = build_transition(prior, acknowledged(prior), outcome(prior, 'intervention', reward=-1))
    assert old.reward == -1
    assert not old.bootstrap
    assert old.bc_weight == 0
    human = acknowledged(corrected, 'human')
    human.joints[0] += 0.1
    unconfirmed = build_transition(corrected, human, outcome(corrected, 'success', 300, 1))
    confirmed = build_transition(corrected, human, outcome(corrected, 'success', 300, 1, True))
    assert unconfirmed.bc_weight == 0
    assert confirmed.bc_weight == 1
    assert confirmed.reward == 1
    assert torch.equal(confirmed.applied_target[JOINTS], human.joints)


def test_requires_command_identity_and_reward_alignment():
    row = decision()
    applied = acknowledged(row)
    end = outcome(row, 'failure', reward=-1)
    with pytest.raises(ValueError, match='IDs must match'):
        build_transition(row, replace(applied, decision_id='old'), end)
    with pytest.raises(ValueError, match='interval boundary'):
        build_transition(row, applied, replace(end, boundary_ns=applied.applied_ns))
    with pytest.raises(ValueError, match='at the boundary'):
        build_transition(row, applied, outcome(row), successor=decision('next', 201))
    with pytest.raises(ValueError, match='successful human correction'):
        build_transition(row, applied, replace(end, kind='success', bc_confirmed=True))


def test_rejects_unmatched_joint_and_gripper_commands():
    row = decision()
    applied = acknowledged(row)
    end = outcome(row, 'truncated')
    with pytest.raises(ValueError, match='14D post-mux'):
        build_transition(row, replace(applied, joints=applied.joints + 0.1), end)
    with pytest.raises(ValueError, match='do not match'):
        build_transition(row, replace(applied, grippers=applied.grippers + 0.1), end)
    altered = row.requested_target.clone()
    altered[7] += 0.1
    row = replace(row, requested_target=altered)
    with pytest.raises(ValueError, match='frozen reference grippers'):
        build_transition(row, acknowledged(row), end)


def test_human_replay_target_must_have_normalized_grippers():
    row = decision()
    accepted = replace(acknowledged(row, 'human'), grippers=torch.tensor([0., 1.1]))
    with pytest.raises(ValueError, match='normalized'):
        build_transition(row, accepted, outcome(row, 'success', reward=1., bc_confirmed=True))
