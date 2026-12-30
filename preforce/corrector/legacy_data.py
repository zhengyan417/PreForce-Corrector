"""Causal wrench sampling and time-aligned, episode-disjoint cached datasets."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_data(root, config):
    root = Path(root)
    prepared = json.loads((root/'config.json').read_text())
    keys = ['force_mean', 'force_scale', 'fps', 'force_period_s', 'history_points',
            'joint_indices', 'execute_k', 'horizon', 'residual_limit_rad', 'image_size', 'reference_clock', 'phase_alignment']
    if any(prepared[k] != config[k] for k in keys):
        raise ValueError('Prepared input/label contract differs from adapter configuration')
    manifest = json.loads((root/'manifest.json').read_text())
    records = list(manifest['episodes'].values())+manifest['references']
    plan = {r['path']: r for r in manifest.get('reference_plan', [])}
    if len(plan) != len(manifest.get('reference_plan', [])) or len({r['path'] for r in manifest['references']}) != len(manifest['references']):
        raise ValueError('Duplicate reference paths in fixed plan or cache')
    for record in records:
        if digest(root/record['path']) != record['sha256']:
            raise ValueError(f'Immutable data checksum mismatch: {record["path"]}')
    for record in manifest['references']:
        expected = plan.get(record['path'])
        if expected is None or any(record.get(k) != expected[k]
                     for k in ['episode', 'frame', 'seed', 'query_time', 'fixture'] if k in expected):
            raise ValueError('Cached reference differs from the fixed query plan')
    runtime = manifest.get('cache_runtime', {})
    contract = {'episodes': {k: v['sha256'] for k,v in manifest['episodes'].items()},
        'splits': manifest['splits'], 'diagnostic_test_episodes': manifest.get('diagnostic_test_episodes', []),
        'reference_plan': manifest.get('reference_plan', []), 'config': {k: config[k] for k in keys},
        'baseline_identity': manifest.get('baseline_identity'),
        'source_manifest_sha256': manifest.get('source_manifest_sha256'),
        'force_contract_sha256': manifest.get('force_contract_sha256'),
        'runtime': {k: runtime.get(k) for k in ['torch', 'cuda', 'backend', 'is_history', 'clip_to_bounds']}}
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def training_view_sha(manifest):
    episodes = set(manifest['splits']['train']+manifest['splits']['validation'])
    # Preserve the dataset's sample order: reordering training inputs changes resume semantics.
    view = [(r['path'], r['episode'], r['query_time'], r['sha256'])
            for r in manifest['references'] if r['episode'] in episodes]
    return hashlib.sha256(json.dumps(view, separators=(',', ':')).encode()).hexdigest()


def episode_split(ids, seed):
    ids = np.array(sorted(ids))
    order = np.random.default_rng(seed).permutation(ids)
    n_val = max(1, round(len(ids) * .1))
    if len(ids) < 3:
        raise ValueError('Need at least three complete episodes for disjoint splits')
    return {'train': sorted(order[2*n_val:].tolist()), 'validation': sorted(order[:n_val].tolist()),
            'test': sorted(order[n_val:2*n_val].tolist())}


def causal_history(times, values, cutoff, config, validity=None):
    """Previous-sample hold. Never interpolates using a future sample."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float32).reshape(-1, 12)
    if len(times) != len(values) or not np.isfinite(times).all() or not np.isfinite(cutoff) or np.any(np.diff(times) < 0):
        raise ValueError('Wrench timestamps must be ordered and aligned with values')
    grid = cutoff + np.arange(1-config['history_points'], 1) * config['force_period_s']
    idx = np.searchsorted(times, grid, side='right') - 1
    exists = idx >= 0
    safe = np.maximum(idx, 0)
    out = np.zeros((len(grid), 12), np.float32)
    valid = np.zeros_like(out, dtype=bool)
    if len(times):
        out[exists] = values[safe[exists]]
        valid[exists] = np.isfinite(out[exists])
        if validity is not None:
            valid[exists] &= np.asarray(validity, bool).reshape(-1, 12)[safe[exists]]
        # A held reading is dated by its source, not relabelled as a new measurement.
        dt = np.where(exists, times[safe] - cutoff, grid - cutoff)
    else:
        dt = grid - cutoff
    return np.where(valid, out, 0.), valid, dt.astype(np.float32)


def weak_contact(values, scale, config):
    """Causal hysteresis labels, not physical contact ground truth."""
    values = np.asarray(values, np.float64).reshape(-1, 12)
    labels = np.zeros(len(values), np.float32)
    known = np.zeros(len(values), np.float32)
    reference = values[0].copy()
    active, on_count, off_count = False, 0, 0
    for i, value in enumerate(values):
        if not np.isfinite(value).all() or not np.isfinite(reference).all():
            if np.isfinite(value).all():
                reference = value.copy()
            continue
        score = np.linalg.norm(((value-reference) / np.asarray(scale)).reshape(2, 6), axis=-1).max()
        on_count = on_count + 1 if score >= config['contact_on_z'] else 0
        off_count = off_count + 1 if score <= config['contact_off_z'] else 0
        if on_count >= 3:
            active = True
        if off_count >= 10:
            active = False
        if not active:
            reference = .995 * reference + .005 * value
        labels[i] = active
        known[i] = i >= config['history_points']
    return labels, known


def reference_segment(actions, position, config):
    """Interpolate old absolute targets without reanchoring them to new state."""
    n = config['horizon']
    index = np.arange(n, dtype=np.float64) + position
    valid = (index >= 0) & (index < min(config['execute_k'], len(actions)))
    left = np.floor(np.clip(index, 0, len(actions)-1)).astype(int)
    left = np.minimum(left, min(config['execute_k'], len(actions))-1)
    right = np.minimum(left+1, min(config['execute_k'], len(actions))-1)
    fraction = np.clip(index-left, 0., 1.)[:, None].astype(actions.dtype)
    reference = actions[left] + fraction * (actions[right]-actions[left])
    return reference, valid


def tensor_batch(items, device='cpu'):
    return {k: torch.as_tensor(np.stack([item[k] for item in items]), device=device)
            for k in items[0]}


class ResidualDataset(Dataset):
    def __init__(self, root, split, config, intervention='correct', include_diagnostic_test=False):
        self.root, self.config, self.intervention = Path(root), config, intervention
        if config.get('phase_alignment') != 'recorded_frame_indices':
            raise ValueError('Recorded fixed-rate demonstrations require explicit frame-index alignment')
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        allowed = set(self.manifest['splits'][split])
        if split == 'test' and not include_diagnostic_test:
            allowed -= set(self.manifest.get('diagnostic_test_episodes', []))
        self.episodes = {int(k): dict(np.load(self.root/v['path'], allow_pickle=False))
                         for k, v in self.manifest['episodes'].items() if int(k) in allowed}
        self.references = {r['path']: r for r in self.manifest['references'] if r['episode'] in allowed}
        self.cache = {path: dict(np.load(self.root/path, allow_pickle=False)) for path in self.references}
        self.samples = []
        for path, record in self.references.items():
            episode = self.episodes[record['episode']]
            if (record['frame'] < 0 or record['frame'] >= len(episode['times'])
                    or record['query_time'] != float(episode['times'][record['frame']])):
                raise ValueError('Reference query does not match its recorded observation frame')
            for offset in config['updates_per_chunk']:
                if offset >= config['execute_k']:
                    continue
                # Recorded motion is not advanced by a hypothetical inference wait.
                frame = record['frame']+offset
                if frame < len(episode['times']):
                    now = float(episode['times'][frame])
                    self.samples.append((path, offset, now))
        self.donors = dict(zip(sorted(allowed), np.roll(sorted(allowed), 1).tolist()))
        if intervention == 'mismatch' and len(self.episodes) < 2:
            raise ValueError('Mismatched-force control requires two different episodes')

    def __len__(self):
        return len(self.samples)

    def sample(self, index):
        path, offset, now = self.samples[index]
        record, reference = self.references[path], self.cache[path]
        episode = self.episodes[record['episode']]
        frame = record['frame']+offset
        donor, cutoff = episode, now
        if self.intervention == 'mismatch':
            donor = self.episodes[self.donors[record['episode']]]
            cutoff = donor['times'][0] + (now-episode['times'][0])/(episode['times'][-1]-episode['times'][0])*(donor['times'][-1]-donor['times'][0])
        elif self.intervention == 'lag':
            cutoff = now - .1
        force, valid, dt = causal_history(donor['force_times'], donor['force'], cutoff, self.config)
        if self.intervention == 'lag':
            dt -= np.float32(.1)
        if self.intervention == 'shuffle':
            order = np.random.default_rng(index).permutation(len(force))
            force, valid = force[order], valid[order]
        if self.intervention == 'missing':
            force[:], valid[:] = 0., False
        if self.intervention == 'zero':
            force[:] = 0.
        ref, target_valid = reference_segment(reference['actions'], offset, self.config)
        # Fixed-rate demonstration steps have known indices. Searching rounded timestamps
        # can select the previous frame even when they differ by only a few nanoseconds.
        target_index = frame + np.arange(self.config['horizon'])
        target_valid &= target_index < len(episode['times'])
        target = episode['commands'][np.clip(target_index, 0, len(episode['times'])-1)]
        command_valid = episode['command_valid'][np.clip(target_index, 0, len(episode['times'])-1)]
        fidx = max(0, np.searchsorted(episode['force_times'], now, side='right')-1)
        return {'force': force, 'force_valid': valid, 'force_dt': dt,
                'state': episode['states'][frame].astype(np.float32),
                'query_state': reference['query_state'].astype(np.float32), 'reference': ref.astype(np.float32),
                'execution_age': np.float32(offset/self.config['fps']),
                'target_dt': (np.arange(self.config['horizon'])/self.config['fps']).astype(np.float32),
                'target_valid': target_valid, 'command_valid': command_valid,
                'target': target.astype(np.float32),
                'contact': np.float32(episode['contact'][fidx]),
                'contact_valid': np.float32(episode['contact_valid'][fidx])}

    def __getitem__(self, index):
        return {k: torch.as_tensor(v) for k, v in self.sample(index).items()}

    def episode_id(self, index):
        return self.references[self.samples[index][0]]['episode']
