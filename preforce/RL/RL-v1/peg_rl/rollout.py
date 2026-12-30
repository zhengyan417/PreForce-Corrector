"""Build learner replay from synchronized, previously recorded command evidence."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
from torch import Tensor

from .learner import ACTION_DIM, JOINT_INDICES, PegObservation, ReplayTransition, Vector


_GRIPPERS = [7, 15]
_JOINTS = list(JOINT_INDICES)


def _vector(value: Vector, width: int, field: str) -> Tensor:
    vector = torch.as_tensor(value, dtype=torch.float32, device='cpu').detach()
    if vector.shape != (width,) or not torch.isfinite(vector).all():
        raise ValueError(f'{field} must be a finite {width}D vector')
    return vector.clone()


def force_reference(sft_target: Vector, force_joint_delta: Vector) -> Tensor:
    """Compose a frozen SFT command and the aligned force-model joint delta."""
    target = _vector(sft_target, ACTION_DIM, 'SFT target')
    target[_JOINTS] += _vector(force_joint_delta, len(_JOINTS), 'force delta')
    if not torch.isfinite(target).all():
        raise ValueError('SFT plus force target must be finite')
    return target


@dataclass(frozen=True)
class RolloutDecision:
    episode_id: str
    decision_id: str
    observed_ns: int
    observation: PegObservation
    requested_target: Vector

    @classmethod
    def from_reference(
        cls,
        *,
        episode_id: str,
        decision_id: str,
        observed_ns: int,
        token: Vector,
        fk: Vector,
        wrench: Vector,
        sft_target: Vector,
        force_joint_delta: Vector,
        requested_target: Vector,
    ) -> RolloutDecision:
        reference = force_reference(sft_target, force_joint_delta)
        observation = PegObservation(token, fk, wrench, reference).as_tensors()
        return cls(episode_id, decision_id, observed_ns, observation, requested_target)


@dataclass(frozen=True)
class AppliedCommand:
    """Acknowledged target, with joint mux and gripper-driver evidence aligned upstream."""

    episode_id: str
    decision_id: str
    applied_ns: int
    joints: Vector
    grippers: Vector
    authority: Literal['policy', 'human']


@dataclass(frozen=True)
class TransitionOutcome:
    """Boundary for the interval beginning at the acknowledged command timestamp."""

    episode_id: str
    decision_id: str
    boundary_ns: int
    kind: Literal['continue', 'success', 'failure', 'intervention', 'truncated']
    reward: float
    bc_confirmed: bool = False


def build_transition(
    decision: RolloutDecision,
    applied: AppliedCommand,
    outcome: TransitionOutcome,
    *,
    successor: RolloutDecision | None = None,
    joint_match_atol: float = 1e-5,
    gripper_match_atol: float = 1e-5,
    allow_earlier_successor: bool = False,
) -> ReplayTransition:
    """Join the command actually executed with its matched reward and successor.

    Policy steps require a matching mux echo. Human steps require their own applied
    action record and may carry a reviewed BC label. A takeover closes the policy
    interval, so a later human action must be supplied as a separate transition.
    """
    key = (decision.episode_id, decision.decision_id)
    if not all(key) or (applied.episode_id, applied.decision_id) != key or (
        outcome.episode_id, outcome.decision_id
    ) != key:
        raise ValueError('decision, command acknowledgement and outcome IDs must match')
    times = (decision.observed_ns, applied.applied_ns, outcome.boundary_ns)
    if any(type(value) is not int or value < 0 for value in times) or not (
        decision.observed_ns <= applied.applied_ns < outcome.boundary_ns
    ):
        raise ValueError('expected observation <= command acknowledgement < interval boundary')
    if not all(isfinite(x) and x >= 0 for x in (joint_match_atol, gripper_match_atol)):
        raise ValueError('command-match tolerances must be finite and nonnegative')
    if not isfinite(outcome.reward) or type(outcome.bc_confirmed) is not bool:
        raise ValueError('outcome requires a finite reward and a Boolean BC confirmation')
    if outcome.kind not in ('continue', 'success', 'failure', 'intervention', 'truncated'):
        raise ValueError('unknown outcome kind')
    if applied.authority not in ('policy', 'human'):
        raise ValueError('unknown command authority')

    obs = decision.observation.as_tensors()
    if obs.token.ndim != 1:
        raise ValueError('an observation must describe one decision')
    requested = _vector(decision.requested_target, ACTION_DIM, 'requested target')
    joints = _vector(applied.joints, len(_JOINTS), 'post-mux joint target')
    grippers = _vector(applied.grippers, len(_GRIPPERS), 'applied gripper target')
    gripper_evidence = torch.cat((requested[_GRIPPERS], grippers, obs.base_target[_GRIPPERS]))
    if ((gripper_evidence < 0) | (gripper_evidence > 1)).any():
        raise ValueError('requested, applied, and reference grippers must be normalized to [0,1]')
    if applied.authority == 'policy':
        if not torch.allclose(requested[_JOINTS], joints, atol=joint_match_atol, rtol=0):
            raise ValueError('policy command does not match the 14D post-mux joint target')
        if not torch.allclose(requested[_GRIPPERS], grippers, atol=gripper_match_atol, rtol=0):
            raise ValueError('policy grippers do not match their applied targets')
        if not torch.allclose(requested[_GRIPPERS], obs.base_target[_GRIPPERS], atol=gripper_match_atol, rtol=0):
            raise ValueError('policy must retain the frozen reference grippers')
    if outcome.bc_confirmed and (applied.authority != 'human' or outcome.kind != 'success'):
        raise ValueError('BC requires a reviewed successful human correction')
    if outcome.kind == 'intervention' and applied.authority != 'policy':
        raise ValueError('intervention must close the acknowledged policy interval')

    next_observation = None
    bootstrap = outcome.kind == 'continue'
    if bootstrap:
        if successor is None or successor.episode_id != decision.episode_id or (
            not successor.decision_id or successor.decision_id == decision.decision_id
            or type(successor.observed_ns) is not int
            or (not applied.applied_ns < successor.observed_ns <= outcome.boundary_ns
                if allow_earlier_successor else successor.observed_ns != outcome.boundary_ns)
        ):
            raise ValueError('continued transition requires a distinct same-episode observation at the boundary')
        next_observation = successor.observation.as_tensors()
        if next_observation.token.ndim != 1:
            raise ValueError('a successor observation must describe one decision')
    elif successor is not None:
        raise ValueError('terminal or truncated transitions cannot carry a successor')

    actual = torch.empty_like(requested)
    actual[_JOINTS] = joints
    actual[_GRIPPERS] = grippers
    return ReplayTransition(obs, actual, outcome.reward, next_observation, bootstrap, float(outcome.bc_confirmed))
