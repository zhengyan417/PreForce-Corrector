"""Prediction observation capture and safe, CPU single-knot actor."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from .observation import PegObservation
from .actor import JOINTS, PredictiveForceSurprise

SCHEMA = 'peg_predictive_point_v2'
CAP = .01
SYNC_RESIDUAL_CAP = .1
FIELDS = dict(token=(1024,), fk=(14,), wrench=(12,), base_target=(16,), state=(16,),
              previous_target=(16,), plan_reference=(25, 16), query_state=(16,),
              force=(40, 12), force_valid=(40, 12), force_dt=(40,), execution_age=())
EXTRA_FIELDS = tuple(key for key in FIELDS if key not in ('token', 'fk', 'wrench', 'base_target'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def runtime_id(options):
    """Bind replay/checkpoints to the installed model and inference settings.

    Do not rescan GBs of weights at every inference launch. Full checkpoint SHA
    matching is done when importing a supervised initializer.
    """
    base = options['checkpoint']
    def file_stamp(path):
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]

    engine = options.get('vision_engine')
    return dict(model=file_stamp(base / 'model.safetensors'), engine=file_stamp(engine) if engine else None, config=digest(base / 'config.json'),
                norm=digest(base / 'norm_stats.json'), contact=digest(options['context_checkpoint']),
                backend=options['backend'], diffusion_steps=options['diffusion_steps'])


def validate_initializer(seed, base):
    identity = seed.get('baseline_identity')
    hashes = identity.get('checkpoint') if isinstance(identity, dict) else None
    if not isinstance(hashes, dict) or not {'model.safetensors', 'config.json', 'norm_stats.json'} <= hashes.keys():
        raise ValueError('Predictive initializer has no verifiable frozen VLA checkpoint identity')
    for name, sha in sorted(hashes.items(), key=lambda item: item[0].endswith('.safetensors')):
        if name != Path(name).name or not (base / name).is_file() or digest(base / name) != sha:
            raise ValueError(f'Predictive initializer belongs to a different VLA: {name}')


def tensor_batch(rows, device='cpu'):
    if not rows:
        raise ValueError('No predictive decision observations')
    result = {}
    for name, shape in FIELDS.items():
        values = np.asarray([row[name] for row in rows])
        if values.shape != (len(rows), *shape) or (name == 'force_valid' and values.dtype.kind != 'b'):
            raise ValueError(f'Invalid predictive field {name}: {values.shape}')
        dtype = torch.bool if name == 'force_valid' else torch.float32
        value = torch.as_tensor(values, dtype=dtype, device=device)
        if not torch.isfinite(value).all():
            raise ValueError(f'Non-finite predictive field {name}')
        result[name] = value
    age = result['execution_age']
    knot = (age * 50).round().long()
    if (result['force_dt'] > 0).any() or (knot < 0).any() or (knot >= 25).any() or not torch.allclose(age, knot / 50., atol=1e-6, rtol=0):
        raise ValueError('Invalid wrench causality or predictive knot phase')
    plan = result['plan_reference'][torch.arange(len(rows), device=device), knot].clone()
    plan[:, [7, 15]] = plan[:, [7, 15]].clamp(0, 1)
    if not torch.allclose(plan, result['base_target'], atol=1e-6, rtol=0):
        raise ValueError('Predictive base target does not match the active reference knot')
    return result


@dataclass(frozen=True)
class PredictiveObservation(PegObservation):
    extra: dict
    contract: dict

    def row(self):
        return {name: getattr(self, name) for name in ('token', 'fk', 'wrench', 'base_target')} | self.extra

    def journal(self):
        ordinary = {name: getattr(self, name).tolist() for name in ('token', 'fk', 'wrench', 'base_target')}
        return ordinary | {'predictive': dict(schema=SCHEMA, contract=self.contract,
                    **{key: np.asarray(value).tolist() for key, value in self.extra.items()})}


def causal_window(sample):
    """40 fixed 5 ms knots; take the most recent available causal samples only."""
    if sample.sampled_ns is None or sample.force_times_ns is None or sample.force_values is None:
        raise ValueError('Predictive collection requires the paired force stream and snapshot clock')
    times = np.asarray(sample.force_times_ns)
    values = np.asarray(sample.force_values, dtype=np.float32)
    out = np.zeros((40, 12), dtype=np.float32)
    valid = np.zeros_like(out, dtype=bool)
    dt = np.arange(-39, 1, dtype=np.float32) * .005
    if times.ndim != 1 or times.dtype.kind not in 'iu' or values.shape != (len(times), 12):
        raise ValueError('Invalid predictive wrench buffer shape')
    if not len(times):
        return out, valid, dt
    cutoff = sample.sampled_ns
    times = times.astype(np.int64)
    if np.any(np.diff(times) < 0) or times[-1] > cutoff or times[-1] != sample.wrench_ns:
        raise ValueError('Invalid predictive wrench source times')
    grid = cutoff + np.arange(-39, 1) * 5_000_000
    index = np.searchsorted(times, grid, side='right') - 1
    keep = index >= 0
    keep &= (grid - times[np.maximum(index, 0)]) <= 10_000_000
    out[keep] = values[index[keep]]
    valid[keep] = np.isfinite(out[keep])
    dt[keep] = (times[index[keep]] - cutoff) * 1.e-9
    return np.where(valid, out, 0.), valid, dt


class PredictiveReference:
    """Bind the current plan (RTC-aligned if applicable) without an additional correction."""
    def __init__(self, contract):
        self.contract = contract

    def bind(self, actions, query_state):
        contract = self.contract
        plan = np.asarray(actions, dtype=np.float32)[:25].copy()
        query_state = np.asarray(query_state, dtype=np.float32).copy()
        if plan.shape != (25, 16) or query_state.shape != (16,) or not all(
            np.isfinite(v).all() for v in (plan, query_state)
        ):
            raise ValueError('Expected a finite 25-knot raw plan and query state')

        class Bound:
            def __call__(self, index, nominal, sample):
                ref = nominal.copy()
                ref[[7, 15]] = ref[[7, 15]].clip(0., 1.)
                return ref

            def observation(self, ordinary, index, sample, previous):
                force, valid, dt = causal_window(sample)
                return PredictiveObservation(*ordinary._fields(),
                    dict(state=np.asarray(sample.joint_state, dtype=np.float32).copy(), previous_target=previous.copy(),
                         plan_reference=plan, query_state=query_state, force=force, force_valid=valid,
                         force_dt=dt, execution_age=index / 50.), contract)

        return Bound()


def predictive_for_checkpoint(path, contract, joint_step, *, residual_cap=CAP):
    if path is None:
        return lambda obs: obs.base_target  # raw VLA warm-up, still records full features
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('architecture') != PredictiveForceSurprise.architecture
            or payload.get('contract') != contract or payload.get('actor_updates', 0) <= 0):
        raise ValueError('Expected a jointly trained predictive checkpoint for this model/encoder')
    step = np.broadcast_to(joint_step, (14,)).astype(np.float32).tolist()
    if step != payload['joint_step']:
        raise ValueError('Live joint slew limits differ from the predictive training checkpoint')
    # Keep the small per-point residual Actor on CPU by default. The shared
    # The GPU may be occupied by the resident VLA/context runtime; a second
    # CUDA allocator for the Actor can OOM even though the Actor is small.
    # Explicit opt-in is available after profiling with the live GPU load.
    requested_device = os.getenv('DM05_PREDICTIVE_ACTOR_DEVICE', 'cpu').strip().lower()
    if requested_device not in {'cpu', 'cuda'}:
        raise ValueError('DM05_PREDICTIVE_ACTOR_DEVICE must be cpu or cuda')
    if requested_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Predictive Actor CUDA was explicitly requested but is unavailable')
    device = torch.device(requested_device)
    model = PredictiveForceSurprise(payload['actor_config']).to(device).eval()
    model.load_state_dict(payload['learner']['actor'], strict=True)
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Predictive checkpoint contains non-finite weights')
    if not torch.equal(model.force_scale, torch.tensor(model.config['force_scale'], device=device)) or not torch.equal(
        model.force_mean, torch.tensor(model.config['force_mean'], device=device)
    ):
        raise ValueError('Predictive force statistics disagree with checkpoint metadata')
    if not torch.equal(model.limit, torch.tensor(payload['actor_config']['residual_limit_rad'], device=device)) or (model.limit > residual_cap).any():
        raise ValueError('Predictive weights exceed the live residual cap or metadata differs')

    @torch.inference_mode()
    def act(obs):
        batch = tensor_batch([obs.row()], device=device)
        action = obs.base_target.copy()
        proposed = model(batch)[0].detach().cpu().numpy()
        # Keep the full-precision raw reference on sensor dropout or zero residual.
        action[list(JOINTS)] += proposed - batch['base_target'][0, list(JOINTS)].detach().cpu().numpy()
        return action

    return act
