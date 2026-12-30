"""Training-side projection and critics for the predictive actor."""
import torch
from torch import nn

from script.dm05_inference.actor import CONTACT_WIDTH, JOINTS, PredictiveForceSurprise


def project_joints(batch, joint_target, limits, joint_step):
    """Match the executor's slew/residual intersection, including its nominal bridge."""
    ref = batch['base_target'][:, list(JOINTS)]
    previous = batch['previous_target'][:, list(JOINTS)]
    last_lo, last_hi = previous - joint_step, previous + joint_step
    lo = torch.maximum(ref - limits, last_lo)
    hi = torch.minimum(ref + limits, last_hi)
    bridge = torch.minimum(torch.maximum(ref, last_lo), last_hi)
    return torch.where(lo <= hi, torch.minimum(torch.maximum(joint_target, lo), hi), bridge)


class PredictiveCritic(nn.Module):
    """Independent projection of plan/state/innovation/contact/direct plus action."""
    def __init__(self, encoder_width, hidden):
        super().__init__()
        def projection(in_features):
            return nn.Sequential(nn.Linear(in_features, hidden), nn.LayerNorm(hidden))
        self.observation = nn.ModuleList(projection(n) for n in (
            encoder_width, encoder_width, encoder_width, CONTACT_WIDTH, 16 + 14 + 12 + 16 + 16 + 1,
        ))
        self.action = projection(14)
        self.value = nn.Sequential(nn.Linear(6 * hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch, encoded, command):
        direct = torch.cat(tuple(batch[k] for k in ('state', 'fk', 'wrench', 'base_target', 'previous_target'))
                           + (batch['execution_age'][:, None],), -1)
        features = tuple(layer(x.detach()) for layer, x in zip(self.observation, (*encoded[0], direct), strict=True))
        return self.value(torch.cat((*features, self.action(command)), -1)).squeeze(-1)
