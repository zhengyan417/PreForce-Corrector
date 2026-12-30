"""TD3+BC for the predictive force Actor, with a global delayed-update clock."""
from copy import deepcopy
from math import isfinite

import torch
from torch.nn import functional as F

from .predictive_actor import JOINTS, PredictiveCritic, PredictiveForceSurprise, project_joints

RECIPE_VERSION = 'predictive_pdf_loss_v1'


class PredictiveTD3BC:
    def __init__(self, config, joint_step, *, device='cpu', actor_lr=1.e-4, critic_lr=3.e-4,
                 gamma=.99, tau=.005, policy_delay=2, q_weight=2.5, bc_weight=1., anchor_weight=.1,
                 target_noise=.2, target_noise_clip=.5, critic_width=256):
        values = (actor_lr, critic_lr, gamma, tau, q_weight, bc_weight, anchor_weight, target_noise, target_noise_clip)
        if not all(isfinite(x) and x >= 0 for x in values) or not (.0 < gamma <= 1 and .0 < tau <= 1) or min(actor_lr, critic_lr) <= 0 or policy_delay < 1 or critic_width < 1:
            raise ValueError('Invalid TD3+BC recipe')
        self.config = dict(actor_lr=actor_lr, critic_lr=critic_lr, gamma=gamma, tau=tau,
                           policy_delay=policy_delay, q_weight=q_weight, bc_weight=bc_weight,
                           anchor_weight=anchor_weight, target_noise=target_noise, target_noise_clip=target_noise_clip,
                           critic_width=critic_width)
        self.device = torch.device(device)
        self.actor = PredictiveForceSurprise(config).to(device).freeze_encoders()
        self._zero_residual_head()
        self.joint_step = torch.as_tensor(joint_step, device=device, dtype=torch.float32)
        if self.joint_step.shape != (14,) or not torch.isfinite(self.joint_step).all() or not (self.joint_step > 0).all():
            raise ValueError('Expected 14 finite positive joint slew caps')
        self.qs = torch.nn.ModuleList(PredictiveCritic(config['hidden_size'], critic_width) for _ in range(2)).to(device)
        self.targets = deepcopy(self.qs).requires_grad_(False)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.anchor = deepcopy(self.actor).requires_grad_(False)
        self.actor_opt = torch.optim.Adam([p for p in self.actor.parameters() if p.requires_grad], lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.qs.parameters(), lr=critic_lr)
        self.updates = self.actor_updates = 0

    def _zero_residual_head(self):
        head = self.actor.action_head[-1]
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)

    def init_supervised(self, seed):
        self.actor.initialize_supervised(seed)
        self._zero_residual_head()
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.anchor.load_state_dict(self.actor.state_dict())

    def step(self, obs, command, reward, bootstrap, successor, *, update_actor):
        cfg = self.config
        limit = self.actor.limit
        with torch.no_grad():
            encoded = self.actor.encode(obs)
            y = reward.clone()
            if bootstrap.any():
                nxt = {k: v[bootstrap] for k, v in successor.items()}
                nxt_encoded = self.target_actor.encode(nxt)
                target = self.target_actor(nxt, nxt_encoded)
                noise = (torch.randn_like(target) * cfg['target_noise']).clamp(
                    -cfg['target_noise_clip'], cfg['target_noise_clip'])
                nxt_action = project_joints(nxt, target + noise * limit, limit, self.joint_step)
                ref = nxt['base_target'][:, list(JOINTS)]
                # The live slew bridge can exceed the residual bound when the intervals do not intersect.
                # This is a Bellman target, not a command; enforce the PDF residual bound even then.
                nxt_action = nxt_action.clamp(ref - limit, ref + limit)
                y[bootstrap] += cfg['gamma'] * torch.minimum(*(q(nxt, nxt_encoded, nxt_action) for q in self.targets))
        critic_loss = sum(F.mse_loss(q(obs, encoded, command), y) for q in self.qs)
        if not torch.isfinite(critic_loss):
            raise FloatingPointError('Non-finite predictive Critic loss')
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.updates += 1
        metrics = dict(critic_loss=critic_loss.item(), target_q=y.mean().item())
        if update_actor and self.updates % cfg['policy_delay'] == 0:
            self.qs.requires_grad_(False)
            try:
                action = self.actor(obs, encoded)
                q = self.qs[0](obs, encoded, action)
                with torch.no_grad():
                    anchor = self.anchor(obs, encoded)
                bc_loss = ((action - command) / limit).square().sum(-1).mean()
                # Both proposals use the same VLA reference, so their difference is delta - delta_0.
                anchor_loss = ((action - anchor) / limit).square().sum(-1).mean()
                loss = -cfg['q_weight'] * q.mean() + cfg['bc_weight'] * bc_loss + cfg['anchor_weight'] * anchor_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite predictive Actor loss')
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                self.actor_opt.step()
                self.actor_updates += 1
                metrics.update(actor_loss=loss.item(), bc_loss=bc_loss.item(), anchor_loss=anchor_loss.item())
            finally:
                self.qs.requires_grad_(True)
            with torch.no_grad():
                for slow, fast in zip(self.targets.parameters(), self.qs.parameters(), strict=True):
                    slow.lerp_(fast, cfg['tau'])
                for slow, fast in zip(self.target_actor.parameters(), self.actor.parameters(), strict=True):
                    if fast.requires_grad:
                        slow.lerp_(fast, cfg['tau'])
        return metrics

    def state_dict(self):
        fields = ('actor', 'qs', 'targets', 'target_actor', 'anchor', 'actor_opt', 'critic_opt')
        return {k: getattr(self, k).state_dict() for k in fields} | {
            'updates': self.updates, 'actor_updates': self.actor_updates,
            'recipe_version': RECIPE_VERSION, 'recipe': self.config}

    def load_state_dict(self, state):
        if state.get('recipe_version') != RECIPE_VERSION:
            raise ValueError('Checkpoint uses a different predictive TD3+BC formula; restart Critic warmup with --predictive-init')
        if state['recipe'] != self.config:
            raise ValueError('Resume recipe differs from saved predictive TD3+BC config')
        for key in ('actor', 'qs', 'targets', 'target_actor', 'anchor', 'actor_opt', 'critic_opt'):
            getattr(self, key).load_state_dict(state[key])
        self.updates, self.actor_updates = state['updates'], state['actor_updates']
