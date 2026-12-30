"""Causal action-conditioned wrench prediction and bounded joint correction."""
import torch
from torch import nn
import torch.distributed as dist

JOINTS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)


class PredictiveForceSurprise(nn.Module):
    architecture = 'predictive_force_surprise_v1'

    def __init__(self, config, use_force=True):
        super().__init__()
        self.config, self.use_force = config, use_force
        width = config['hidden_size']
        self.register_buffer('force_mean', torch.tensor(config['force_mean'], dtype=torch.float32))
        self.register_buffer('force_scale', torch.tensor(config['force_scale'], dtype=torch.float32))
        self.register_buffer('limit', torch.tensor(config['residual_limit_rad'], dtype=torch.float32))
        if not (self.force_scale > 0).all() or not (self.limit > 0).all():
            raise ValueError('Nonpositive normalization scale or residual limit')
        self.plan_encoder = nn.Sequential(nn.Linear(33, width), nn.SiLU(), nn.Linear(width, width))
        self.prediction = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, 24))
        self.force_cell = nn.GRUCell(25, width)
        self.context = nn.Sequential(nn.Linear(49, width), nn.SiLU())
        self.confidence_head = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.gate_head = nn.Linear(width * 3, 1)
        self.action_head = nn.Sequential(nn.Linear(width * 3 + 17, width), nn.SiLU(), nn.Linear(width, 14))
        nn.init.zeros_(self.action_head[-1].weight)
        nn.init.zeros_(self.action_head[-1].bias)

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

    def forward(self, batch, plan_latent=None):
        if (batch['force_dt'] > 1e-6).any():
            raise ValueError('Future wrench timestamps in causal history')
        ref, state = batch['reference'], batch['state']
        if plan_latent is None:
            plan_latent = self.encode_plan(batch['plan_reference'], batch['query_state'])
        history_time = batch['execution_age'][:, None] + batch['force_dt']
        mean, logvar = self.predict_contact(plan_latent, history_time)
        valid = batch['force_valid']
        clean = torch.where(valid, batch['force'], self.force_mean)
        observed = (clean - self.force_mean) / self.force_scale
        # Both operands are in the same physical channels and normalized coordinates.
        innovation = torch.where(valid, (observed - mean.detach()) * torch.exp(-.5 * logvar.detach()), 0.)
        if not self.use_force:
            innovation = torch.zeros_like(innovation)
        encoded = torch.cat((innovation, valid.to(ref.dtype), batch['force_dt'][..., None]), -1)
        hidden = ref.new_zeros((len(ref), self.config['hidden_size']))
        for step in range(encoded.shape[1]):
            updated = self.force_cell(encoded[:, step], hidden)
            hidden = torch.where(valid[:, step].any(-1, keepdim=True), updated, hidden)
        context = self.context(torch.cat((state, batch['query_state'], ref[:, 0] - state,
                                           batch['execution_age'][:, None]), -1))
        fraction = valid.to(ref.dtype).mean((1, 2))
        available = valid.any((1, 2))
        last_time = torch.where(valid.any(-1), batch['force_dt'], -torch.inf).max(-1).values
        age = torch.where(available, (-last_time).clamp_min(0.), torch.ones_like(last_time))
        if not self.use_force:
            fraction, age = torch.ones_like(fraction), torch.zeros_like(age)
        quality = torch.stack((fraction, age.clamp_max(1.)), -1)
        confidence_logits = self.confidence_head(quality).squeeze(-1)
        confidence = confidence_logits.sigmoid() * fraction
        if self.use_force:
            confidence = confidence * (age <= self.config.get('max_input_age_s', .1))
        # Aleatoric uncertainty is calibrated by prediction NLL, not an unconstrained head.
        variance = (logvar.detach().exp() * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
        uncertainty_factor = (1. + variance).rsqrt() if self.use_force else torch.ones_like(variance)
        fused = torch.cat((plan_latent.detach(), context, hidden), -1)
        gate = self.gate_head(fused).squeeze(-1).sigmoid() * confidence * uncertainty_factor
        per_step = torch.cat((fused[:, None].expand(-1, ref.shape[1], -1),
                              ref - state[:, None], batch['target_dt'][..., None]), -1)
        delta = self.action_head(per_step).tanh() * self.limit * gate[:, None, None]
        force_present = available if self.use_force else torch.ones_like(available)
        delta = delta * batch['target_valid'][..., None] * force_present[:, None, None]
        correction = torch.zeros_like(ref)
        correction[..., list(JOINTS)] = delta
        return dict(actions=ref + correction, delta=delta, gate=gate, confidence=confidence,
                    confidence_logits=confidence_logits, history_mean=mean, history_logvar=logvar,
                    innovation=innovation, normalized_observed=observed, plan_latent=plan_latent,
                    observed_age_s=age, valid_fraction=fraction)


def objective(model, batch):
    result = model(batch)
    base = model.module if hasattr(model, 'module') else model
    mask = batch['target_valid'][..., None] * batch['command_valid'][..., list(JOINTS)]
    error = (result['actions'][..., list(JOINTS)] - batch['target'][..., list(JOINTS)]) / base.limit
    delta = result['delta'] / base.limit
    pair_mask = mask[:, 1:] * mask[:, :-1]
    # Future force is used only here, never passed into the action forward path.
    future_mean, future_logvar = base.predict_contact(
        result['plan_latent'], batch['execution_age'][:, None] + batch['target_dt'])
    future_target = torch.where(batch['future_force_valid'], batch['future_force'], base.force_mean)
    future_target = (future_target - base.force_mean) / base.force_scale
    history_error = result['normalized_observed'] - result['history_mean']
    future_error = future_target - future_mean
    history_nll = .5 * (history_error.square() * (-result['history_logvar']).exp() + result['history_logvar'])
    future_nll = .5 * (future_error.square() * (-future_logvar).exp() + future_logvar)
    history_mask = batch['force_valid']
    future_mask = batch['future_force_valid'] & batch['target_valid'][..., None]
    reliability_target = result['valid_fraction'] * torch.exp(-result['observed_age_s'] / .1)
    quality_loss = nn.functional.binary_cross_entropy_with_logits(
        result['confidence_logits'], reliability_target.detach())
    denominators = torch.stack((mask.sum(), pair_mask.sum(), history_mask.sum() + future_mask.sum())).float()
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(denominators)
    fit = (error.square() * mask).sum() * world / denominators[0].clamp_min(1)
    smooth = ((delta[:, 1:] - delta[:, :-1]).square() * pair_mask).sum() * world / denominators[1].clamp_min(1)
    prediction = ((history_nll * history_mask).sum() + (future_nll * future_mask).sum()) * world / denominators[2].clamp_min(1)
    loss = (fit + base.config['prediction_weight'] * prediction
            + base.config['confidence_weight'] * quality_loss
            + base.config['residual_l2_weight'] * delta.square().mean()
            + base.config['smoothness_weight'] * smooth)
    metrics = dict(fit=fit.detach(), prediction_nll=prediction.detach(), confidence_loss=quality_loss.detach(),
                   gate=result['gate'].mean().detach(), confidence=result['confidence'].mean().detach())
    return loss, result, metrics
