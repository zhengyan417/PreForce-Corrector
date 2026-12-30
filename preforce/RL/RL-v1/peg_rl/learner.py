"""TD3+BC for one learned joint correction per executed command.

This module accepts frozen features and absolute targets. It has no runtime robot,
SFT model, force estimator, or observation-normalization dependencies.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


from script.dm05_inference.observation import (ACTION_DIM, JOINT_DIM, JOINT_INDICES, OBS_DIM, OBS_WIDTHS, PegObservation, Vector)


@dataclass(frozen=True)
class ReplayTransition:
    observation: PegObservation
    applied_target: Vector
    reward: float
    next_observation: PegObservation | None
    bootstrap: bool
    bc_weight: float = 0.0


@dataclass(frozen=True)
class ReplayBatch:
    observation: PegObservation
    applied_target: Tensor
    reward: Tensor
    next_observation: PegObservation
    bootstrap: Tensor
    bc_weight: Tensor


def _stack(observations: Sequence[PegObservation]) -> PegObservation:
    fields = zip(*(observation._fields() for observation in observations))
    return PegObservation(*(torch.stack(values) for values in fields))


class ReplayBuffer:
    """Fixed-capacity ring. Sample stored applied commands, including mux decisions.

    An upstream collector owns truncation, intervention provenance, and BC labels.
    A transition without a valid successor must disable bootstrapping. A missing
    successor is represented by a placeholder that the learner never evaluates.
    """

    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if capacity < 1:
            raise ValueError('replay capacity must be positive')
        self.capacity = capacity
        self._data: list[ReplayTransition] = []
        self._next = 0
        self._random = random.Random(seed)

    def __len__(self) -> int:
        return len(self._data)

    def add(self, transition: ReplayTransition) -> None:
        if not isinstance(transition.bootstrap, bool):
            raise ValueError('bootstrap must be a boolean')
        if transition.bootstrap and transition.next_observation is None:
            raise ValueError('bootstrapping requires a valid next observation')
        if not math.isfinite(transition.reward) or not math.isfinite(transition.bc_weight):
            raise ValueError('reward and BC weight must be finite')
        if transition.bc_weight < 0:
            raise ValueError('BC weight must be nonnegative')
        observation = transition.observation.as_tensors()
        next_observation = transition.next_observation
        if next_observation is not None:
            next_observation = next_observation.as_tensors()
        if observation.token.ndim != 1 or (
            next_observation is not None and next_observation.token.ndim != 1
        ):
            raise ValueError('replay transitions require unbatched observations')
        applied_target = torch.as_tensor(
            transition.applied_target, dtype=torch.float32, device='cpu'
        ).detach()
        if applied_target.shape != (ACTION_DIM,) or not torch.isfinite(applied_target).all():
            raise ValueError(f'applied target must be a finite {ACTION_DIM}D vector')
        if next_observation is not None:
            next_observation = PegObservation(
                *(value.clone() for value in next_observation._fields())
            )
        stored = ReplayTransition(
            PegObservation(*(value.clone() for value in observation._fields())),
            applied_target.clone(),
            transition.reward,
            next_observation,
            transition.bootstrap,
            transition.bc_weight,
        )
        if len(self._data) < self.capacity:
            self._data.append(stored)
        else:
            self._data[self._next] = stored
        self._next = (self._next + 1) % self.capacity

    def sample(self, batch_size: int) -> ReplayBatch:
        if not 1 <= batch_size <= len(self._data):
            raise ValueError('batch size must be between 1 and the current replay size')
        transitions = self._random.sample(self._data, batch_size)
        return ReplayBatch(
            _stack([item.observation for item in transitions]),
            torch.stack([item.applied_target for item in transitions]),
            torch.tensor([item.reward for item in transitions], dtype=torch.float32),
            _stack([item.next_observation or item.observation for item in transitions]),
            torch.tensor([item.bootstrap for item in transitions], dtype=torch.bool),
            torch.tensor([item.bc_weight for item in transitions], dtype=torch.float32),
        )


@dataclass(frozen=True)
class TD3BCConfig:
    hidden_dim: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    target_noise: float = 0.2
    target_noise_clip: float = 0.5
    q_weight: float = 2.5
    bc_weight: float = 1.0
    reference_weight: float = 0.1

    def __post_init__(self) -> None:
        if self.hidden_dim < 1 or self.policy_delay < 1:
            raise ValueError('hidden dimension and policy delay must be positive')
        for name in ('gamma', 'tau'):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        for name in (
            'learning_rate', 'target_noise', 'target_noise_clip', 'q_weight', 'bc_weight', 'reference_weight'
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.learning_rate == 0:
            raise ValueError('learning rate must be positive')


def _network(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class ObservationProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256))
            for width in OBS_WIDTHS
        )

    def forward(self, values):
        parts = values.split(OBS_WIDTHS, dim=-1)
        return torch.cat(tuple(branch(x) for branch, x in zip(self.branches, parts)), dim=-1)


class Critic(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.observation = ObservationProjection()
        self.action = nn.Sequential(nn.Linear(JOINT_DIM, 256), nn.LayerNorm(256))
        self.value = _network(1280, hidden_dim, 1)

    def forward(self, inputs):
        obs, joints = inputs.split((OBS_DIM, JOINT_DIM), dim=-1)
        return self.value(torch.cat((self.observation(obs), self.action(joints)), dim=-1))


CommandProjector = Callable[[PegObservation, Tensor], Tensor]


class TD3BCLearner:
    """Bounded absolute joint corrections with shared train/inference projection.

    A command projector receives a batch of frozen observations and proposed
    absolute joint targets. It returns joint targets with the same shape, device,
    dtype, and residual bounds. The callback must preserve autograd for actor
    updates and accept nominal targets unchanged for zero-residual equivalence.
    Keep physical command rejection and emergency stop in the controller.
    """

    def __init__(
        self,
        residual_limits: Vector,
        *,
        command_projector: CommandProjector | None = None,
        config: TD3BCConfig | None = None,
        device: torch.device | str = 'cpu',
    ) -> None:
        self.config = config or TD3BCConfig()
        self.device = torch.device(device)
        limits = torch.as_tensor(residual_limits, dtype=torch.float32, device=self.device)
        if (
            limits.shape != (JOINT_DIM,)
            or not torch.isfinite(limits).all()
            or (limits < 0).any()
            or not (limits > 0).any()
        ):
            raise ValueError(
                f'residual limits must be {JOINT_DIM} finite nonnegative values '
                'with at least one positive'
            )
        self._limits = limits.detach().clone()
        self._joints = torch.tensor(JOINT_INDICES, device=self.device)
        self._project = command_projector
        self.actor, self.critic1, self.critic2 = (model.to(self.device) for model in self._make_models())
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic1 = deepcopy(self.critic1).requires_grad_(False)
        self.target_critic2 = deepcopy(self.critic2).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            [*self.critic1.parameters(), *self.critic2.parameters()], lr=self.config.learning_rate
        )
        self.updates = 0

    @classmethod
    def for_inference(cls, checkpoint, residual_cap):
        """Load the Actor and preserve its trained per-joint residual scales."""
        cap = torch.as_tensor(residual_cap, dtype=torch.float32, device='cpu')
        if cap.ndim != 0 or not cap.isfinite() or cap <= 0:
            raise ValueError('Runtime residual cap must be finite and positive')
        if checkpoint is None:
            learner = cls(cap.expand(JOINT_DIM))
        else:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            horizon = saved.get('horizon', 1)
            if type(horizon) is not int or horizon != 1:
                raise ValueError('Expected a single-point Actor checkpoint')
            state = saved['learner']
            limits = state['limits']
            if not isinstance(limits, Tensor) or limits.dtype != torch.float32:
                raise ValueError('Actor checkpoint residual limits must be a float32 tensor')
            if (limits > cap).any():
                raise ValueError('Actor checkpoint residual limits exceed the runtime cap')
            learner = cls(limits, config=TD3BCConfig(**state['config']))
            learner.actor.load_state_dict(state['actor'])
        learner.actor.eval()
        return learner

    def _make_models(self):
        actor = nn.Sequential(ObservationProjection(), *_network(1024, self.config.hidden_dim, JOINT_DIM))
        nn.init.zeros_(actor[-1].weight)
        nn.init.zeros_(actor[-1].bias)
        return actor, Critic(self.config.hidden_dim), Critic(self.config.hidden_dim)

    def _joint_command(
        self,
        observation: PegObservation,
        actor: nn.Module,
        noise_std: float = 0.0,
        noise_clip: float | None = None,
    ) -> Tensor:
        base_joints = observation.base_target.index_select(-1, self._joints)
        unit_residual = actor(observation._features()).tanh()
        if noise_std:
            noise = torch.randn_like(unit_residual) * noise_std
            if noise_clip is not None:
                noise = noise.clamp(-noise_clip, noise_clip)
            unit_residual = (unit_residual + noise).clamp(-1, 1)
        proposed = base_joints + unit_residual * self._limits
        projected = proposed if self._project is None else self._project(observation, proposed)
        if (
            not isinstance(projected, Tensor)
            or projected.shape != proposed.shape
            or projected.device != proposed.device
            or projected.dtype != proposed.dtype
            or not torch.isfinite(projected).all()
        ):
            raise ValueError(
                'command projector must return finite joint targets of the same '
                'shape, device, and dtype'
            )
        if (
            (projected < base_joints - self._limits)
            | (projected > base_joints + self._limits)
        ).any():
            raise ValueError('joint targets must stay within the residual limits')
        if proposed.requires_grad and not projected.requires_grad:
            raise ValueError('command projector must preserve the actor gradient')
        nominal = (proposed == base_joints).all(dim=-1)
        if ((projected != base_joints).any(dim=-1) & nominal).any():
            raise ValueError('command projector must preserve a nominal joint target')
        return projected

    @torch.no_grad()
    def act(self, observation: PegObservation, *, exploration_std: float = 0.0) -> Tensor:
        """Return the full 16D proposal. Grippers come directly from the base."""
        if not math.isfinite(exploration_std) or exploration_std < 0:
            raise ValueError('exploration standard deviation must be finite and nonnegative')
        obs = observation.as_tensors(self.device)
        unbatched = obs.token.ndim == 1
        if unbatched:
            obs = PegObservation(*(value.unsqueeze(0) for value in obs._fields()))
        joints = self._joint_command(obs, self.actor, exploration_std)
        target = obs.base_target.index_copy(-1, self._joints, joints)
        return target.squeeze(0) if unbatched else target

    @torch.no_grad()
    def _target_values(self, batch: ReplayBatch) -> Tensor:
        target = batch.reward.clone()
        if batch.bootstrap.any():
            successors = batch.next_observation._select(batch.bootstrap)
            joints = self._joint_command(
                successors, self.target_actor, self.config.target_noise, self.config.target_noise_clip
            )
            inputs = torch.cat((successors._features(), joints), dim=-1)
            value = torch.minimum(
                self.target_critic1(inputs), self.target_critic2(inputs)
            ).squeeze(-1)
            target[batch.bootstrap] += self.config.gamma * value
        return target

    def _prepare_batch(self, batch: ReplayBatch) -> ReplayBatch:
        observation = batch.observation.as_tensors(self.device)
        successor = batch.next_observation.as_tensors(self.device)
        if (
            observation.token.ndim != 2
            or observation.token.shape != successor.token.shape
        ):
            raise ValueError(
                'training requires equally sized current and next observation batches'
            )
        size = observation.token.shape[0]
        if not size:
            raise ValueError('training batches must be nonempty')
        scalars = tuple(
            torch.as_tensor(value, device=self.device).detach()
            for value in (batch.reward, batch.bootstrap, batch.bc_weight)
        )
        reward, bootstrap, bc_weight = scalars
        if any(value.shape != (size,) for value in scalars) or bootstrap.dtype != torch.bool:
            raise ValueError('reward, boolean bootstrap, and BC weight must have shape (batch,)')
        applied = torch.as_tensor(
            batch.applied_target, dtype=torch.float32, device=self.device
        ).detach()
        if applied.shape != (size, ACTION_DIM):
            raise ValueError(f'applied targets must have shape (batch, {ACTION_DIM})')
        if not all(torch.isfinite(value).all() for value in (applied, reward, bc_weight)):
            raise ValueError('applied targets, rewards, and BC weights must be finite')
        if (bc_weight < 0).any():
            raise ValueError('BC weights must be nonnegative')
        return ReplayBatch(
            observation, applied, reward.float(), successor, bootstrap, bc_weight.float()
        )

    def train_batch(self, batch: ReplayBatch, *, update_actor: bool = True) -> dict[str, float]:
        batch = self._prepare_batch(batch)
        features = batch.observation._features()
        applied = batch.applied_target.index_select(-1, self._joints)
        inputs = torch.cat((features, applied), dim=-1)
        target = self._target_values(batch)
        q1 = self.critic1(inputs).squeeze(-1)
        q2 = self.critic2(inputs).squeeze(-1)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.updates += 1
        metrics = {'critic_loss': critic_loss.item(), 'target_q': target.mean().item()}
        if self.updates % self.config.policy_delay == 0:
            if update_actor:
                metrics.update(self._train_actor(batch, features, applied))
            self._update_targets()
        return metrics

    def _train_actor(
        self, batch: ReplayBatch, features: Tensor, applied: Tensor
    ) -> dict[str, float]:
        proposed = self._joint_command(batch.observation, self.actor)
        inputs = torch.cat((features, proposed), dim=-1)
        self.critic1.requires_grad_(False)
        try:
            q = self.critic1(inputs).squeeze(-1)
            scale = self.config.q_weight / q.detach().abs().mean().clamp_min(1e-6)
            active = self._limits > 0
            error = (proposed[:, active] - applied[:, active]) / self._limits[active]
            per_item_bc = error.square().mean(dim=-1)
            total_weight = batch.bc_weight.sum()
            denominator = torch.where(total_weight > 0, total_weight, 1.0)
            bc_loss = (per_item_bc * batch.bc_weight).sum() / denominator
            base = batch.observation.base_target.index_select(-1, self._joints)
            reference_loss = ((proposed[:, active] - base[:, active]) / self._limits[active]).square().mean()
            actor_loss = (self.config.bc_weight * bc_loss
                          + self.config.reference_weight * reference_loss - scale * q.mean())
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic1.requires_grad_(True)
        return {'actor_loss': actor_loss.item(), 'bc_loss': bc_loss.item()}

    @torch.no_grad()
    def _update_targets(self) -> None:
        for target, source in (
            (self.target_actor, self.actor),
            (self.target_critic1, self.critic1),
            (self.target_critic2, self.critic2),
        ):
            for slow, fast in zip(target.parameters(), source.parameters()):
                slow.lerp_(fast, self.config.tau)

    def state_dict(self) -> dict:
        return {
            'config': asdict(self.config),
            'limits': self._limits.clone(),
            'updates': self.updates,
            **{name: getattr(self, name).state_dict() for name in (
                'actor', 'critic1', 'critic2', 'target_actor', 'target_critic1',
                'target_critic2', 'actor_optimizer', 'critic_optimizer'
            )},
        }

    def load_state_dict(self, state: dict) -> None:
        if state['config'] != asdict(self.config) or not torch.equal(
            self._limits, state['limits'].to(self.device)
        ):
            raise ValueError('checkpoint TD3 configuration or residual limits do not match')
        for name in ('actor', 'critic1', 'critic2', 'target_actor', 'target_critic1',
                     'target_critic2', 'actor_optimizer', 'critic_optimizer'):
            getattr(self, name).load_state_dict(state[name])
        self.updates = state['updates']
