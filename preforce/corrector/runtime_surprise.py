"""Local adapter runtime. No ROS, publishers, services or robot dependencies."""
import time

import numpy as np
import torch

from .legacy_data import causal_history, reference_segment, tensor_batch
from .model_surprise import PredictiveForceSurprise


def load_adapter(path, device='cpu', baseline_identity=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if baseline_identity is not None and checkpoint.get('baseline_identity') != baseline_identity:
        raise ValueError('Adapter belongs to a different frozen Baseline identity')
    if checkpoint.get('architecture') != PredictiveForceSurprise.architecture:
        raise ValueError('Checkpoint architecture mismatch')
    model = PredictiveForceSurprise(checkpoint['config'], checkpoint['use_force']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), checkpoint


class Corrector:
    def __init__(self, model):
        self.model, self.config = model.eval(), model.config
        self.device = next(model.parameters()).device
        self.actions = self.query_state = None
        self.query_time = self.start_time = None

    @torch.inference_mode()
    def begin(self, actions, query_state, query_time, start_time):
        actions = np.asarray(actions)
        query_state = np.asarray(query_state)
        if actions.shape != (50, 16) or not np.isfinite(actions).all():
            raise ValueError('Reference must be finite 50 x 16 absolute targets')
        if query_state.shape != (16,) or not np.isfinite(query_state).all():
            raise ValueError('Query state must be finite 16D')
        if not np.isfinite([query_time, start_time]).all() or start_time < query_time:
            raise ValueError('Execution cannot start before the observation query')
        self.actions, self.query_state = actions.copy(), query_state.copy()
        self.query_time, self.start_time = float(query_time), float(start_time)
        plan = torch.as_tensor(self.actions[:self.config['execute_k']], device=self.device, dtype=torch.float32)[None]
        anchor = torch.as_tensor(self.query_state, device=self.device, dtype=torch.float32)[None]
        self.plan_latent = self.model.encode_plan(plan, anchor)

    @torch.inference_mode()
    def correct(self, now, state, force_times, force_values, force_valid=None, enabled=True):
        if not np.isfinite(now):
            raise ValueError('Correction time must be finite')
        position = (now-self.start_time)*self.config['fps']
        if position < 0 or position >= self.config['execute_k']:
            return None  # Never restart an expired reference from action zero.
        reference, available = reference_segment(self.actions, position, self.config)
        if not enabled:
            return {'actions': reference, 'valid': available, 'gate': 0., 'elapsed_s': 0.}
        force, valid, dt = causal_history(force_times, force_values, now, self.config, force_valid)
        if not valid.any():
            return {'actions': reference, 'valid': available, 'gate': 0., 'elapsed_s': 0.}
        if np.shape(state) != (16,) or not np.isfinite(state).all():
            raise ValueError('Current state must be finite 16D')
        sample = {'plan_reference': self.actions[:self.config['execute_k']].astype(np.float32), 'reference': reference.astype(np.float32), 'target_valid': available,
                  'query_state': self.query_state.astype(np.float32), 'state': np.asarray(state, np.float32),
                  'execution_age': np.float32(now-self.start_time), 'force': force, 'force_valid': valid,
                  'force_dt': dt, 'target_dt': (np.arange(self.config['horizon'])/self.config['fps']).astype(np.float32)}
        batch = tensor_batch([sample], self.device)
        started = time.perf_counter()
        result = self.model(batch, plan_latent=self.plan_latent)
        # Copy only the physical correction; preserve reference and gripper precision.
        delta = result['delta'][0].cpu().numpy()
        if not np.isfinite(delta).all():
            raise FloatingPointError('Adapter produced a nonfinite correction')
        output = reference.copy()
        output[:, self.config['joint_indices']] += delta
        return {'actions': output, 'valid': available, 'gate': float(result['gate'][0]),
                'elapsed_s': time.perf_counter()-started}
