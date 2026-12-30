"""Predictive residual Actor; compatible with the supervised surprise encoder."""
import torch
from torch import nn

CONTACT_WIDTH = 1024
JOINTS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)


class PredictiveForceSurprise(nn.Module):
    architecture = 'predictive_force_surprise_rl_v2'

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width = config['hidden_size']
        self.register_buffer('force_mean', torch.tensor(config['force_mean'], dtype=torch.float32))
        self.register_buffer('force_scale', torch.tensor(config['force_scale'], dtype=torch.float32))
        self.register_buffer('limit', torch.tensor(config['residual_limit_rad'], dtype=torch.float32))
        for name, size in (('force_mean', 12), ('force_scale', 12), ('limit', 14)):
            value = getattr(self, name)
            if value.shape != (size,) or not torch.isfinite(value).all():
                raise ValueError(f'{name} must be finite and {size}-dimensional')
        if (self.force_scale <= 0).any() or (self.limit <= 0).any():
            raise ValueError('Nonpositive normalization scale or residual limit')
        if (config['fps'] != 50 or config['execute_k'] != 25
                or config['history_points'] != 40 or config['force_period_s'] != .005
                or list(config['joint_indices']) != list(JOINTS)
                or not 0 < config.get('max_input_age_s', .1) <= .1):
            raise ValueError('Predictive Actor requires the 25-knot / 40-wrench contract')
        self.plan_encoder = nn.Sequential(nn.Linear(33, width), nn.SiLU(), nn.Linear(width, width))
        self.prediction = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, 24))
        self.force_cell = nn.GRUCell(25, width)
        self.context = nn.Sequential(nn.Linear(49, width), nn.SiLU())
        self.confidence_head = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.gate_head = nn.Linear(width * 3 + CONTACT_WIDTH, 1)
        self.action_head = nn.Sequential(nn.Linear(width * 3 + CONTACT_WIDTH + 17, width), nn.SiLU(), nn.Linear(width, 14))

    def encode_plan(self, plan, query_state):
        # Cache once per chunk. Current execution state does not enter this prediction.
        time = torch.arange(plan.shape[1], device=plan.device, dtype=plan.dtype) / self.config['fps']
        features = torch.cat((plan - query_state[:, None],
                              query_state[:, None].expand_as(plan),
                              time[None, :, None].expand(len(plan), -1, -1)), -1)
        return self.plan_encoder(features).mean(1)

    def predict_contact(self, plan_latent, query_relative_time):
        features = torch.cat((plan_latent[:, None].expand(-1, query_relative_time.shape[1], -1),
                              query_relative_time[..., None]), -1)
        mean, logvar = self.prediction(features).chunk(2, -1)
        return mean, logvar.clamp(-4., 4.)

    def encode(self, batch, plan_latent=None):
        if (batch['force_dt'] > 1e-6).any():
            raise ValueError('Future wrench timestamps in causal history')
        ref, state = batch['base_target'], batch['state']
        if plan_latent is None:
            plan_latent = self.encode_plan(batch['plan_reference'], batch['query_state'])
        history_time = batch['execution_age'][:, None] + batch['force_dt']
        mean, logvar = self.predict_contact(plan_latent, history_time)
        valid = batch['force_valid']
        clean = torch.where(valid, batch['force'], self.force_mean)
        observed = (clean - self.force_mean) / self.force_scale
        # Both operands are in the same physical channels and normalized coordinates.
        innovation = torch.where(valid, (observed - mean.detach()) * torch.exp(-.5 * logvar.detach()), 0.)
        encoded = torch.cat((innovation, valid.to(ref.dtype), batch['force_dt'][..., None]), -1)
        hidden = ref.new_zeros((len(ref), self.config['hidden_size']))
        for step in range(encoded.shape[1]):
            updated = self.force_cell(encoded[:, step], hidden)
            hidden = torch.where(valid[:, step].any(-1, keepdim=True), updated, hidden)
        context = self.context(torch.cat((state, batch['query_state'], ref - state,
                                           batch['execution_age'][:, None]), -1))
        fraction = valid.to(ref.dtype).mean((1, 2))
        available = valid.any((1, 2))
        last_time = torch.where(valid.any(-1), batch['force_dt'], -torch.inf).max(-1).values
        age = torch.where(available, (-last_time).clamp_min(0.), torch.ones_like(last_time))
        quality = torch.stack((fraction, age.clamp_max(1.)), -1)
        confidence_logits = self.confidence_head(quality).squeeze(-1)
        confidence = confidence_logits.sigmoid() * fraction
        confidence = confidence * (age <= self.config.get('max_input_age_s', .1))
        # Aleatoric uncertainty is calibrated by prediction NLL, not an unconstrained head.
        variance = (logvar.detach().exp() * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
        uncertainty_factor = (1. + variance).rsqrt()
        # This feature is produced by the existing, frozen VLM/FK/wrench
        # contact encoder (Action Expert + Transformer Query Readout).
        return (plan_latent, context, hidden, batch['token']), confidence * uncertainty_factor

    def joint_proposal(self, batch, encoded, noise=None):
        parts, reliability = encoded
        fused = torch.cat(parts, -1)
        ref = batch['base_target']
        gate = self.gate_head(fused).squeeze(-1).sigmoid() * reliability
        per_step = torch.cat((fused, ref - batch['state'], batch['execution_age'][:, None]), -1)
        unit = self.action_head(per_step).tanh()
        if noise is not None:
            unit = (unit + noise).clamp(-1., 1.)
        return ref[:, list(JOINTS)] + unit * self.limit * gate[:, None]

    def forward(self, batch, encoded=None, noise=None):
        return self.joint_proposal(batch, self.encode(batch) if encoded is None else encoded, noise)

    def freeze_encoders(self):
        self.requires_grad_(False)
        self.gate_head.requires_grad_(True)
        self.action_head.requires_grad_(True)
        return self

    @torch.no_grad()
    def initialize_supervised(self, seed):
        """Verify the old architecture and transfer compatible weights, not old RL state."""
        if seed.get('architecture') != 'predictive_force_surprise_v1' or seed.get('use_force') is not True:
            raise ValueError('Expected a supervised predictive-force checkpoint')
        source = dict(seed['model'])
        width = self.config['hidden_size'] * 3
        for key in ('gate_head.weight', 'action_head.0.weight'):
            old = source[key]
            source[key] = torch.cat((old[:, :width], old.new_zeros((len(old), CONTACT_WIDTH)), old[:, width:]), -1)
        # Adopt the selected live cap, not the larger supervised cap.
        source['limit'] = self.limit.clone()
        self.load_state_dict(source, strict=True)
        if not all(torch.isfinite(p).all() for p in self.parameters()):
            raise ValueError('Non-finite supervised weights')
