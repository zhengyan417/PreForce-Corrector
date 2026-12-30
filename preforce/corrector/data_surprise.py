"""Full-data view with training-only future targets and an immutable original plan."""
import numpy as np
from .legacy_data import ResidualDataset, causal_history
from .legacy_data import digest, training_view_sha, verify_data


class SurpriseDataset(ResidualDataset):
    def __init__(self, root, split, config, intervention='correct'):
        super().__init__(root, split, config, intervention=intervention)
        self.augment = split == 'train' and intervention == 'correct'

    def sample(self, index):
        sample = super().sample(index)
        path, offset, now = self.samples[index]
        record = self.references[path]
        episode = self.episodes[record['episode']]
        length = self.config['horizon']
        sample['plan_reference'] = self.cache[path]['actions'][:self.config['execute_k']].astype(np.float32)
        times = episode['force_times']
        target_times = now + np.arange(length) / self.config['fps']
        positions = np.searchsorted(times, target_times, side='right') - 1
        safe = positions.clip(0, max(len(times) - 1, 0))
        values = episode['force'][safe].astype(np.float32)
        exists = (positions >= 0) & (target_times <= times[-1] + 1e-7)
        source_gap = target_times - times[safe]
        fresh = source_gap <= self.config.get('prediction_target_max_age_s', .010)
        valid = np.isfinite(values) & exists[:, None] & fresh[:, None]
        sample['future_force'] = np.where(valid, values, 0.).astype(np.float32)
        sample['future_force_valid'] = valid
        if self.augment:
            # Deterministic sensor corruption teaches the metadata quality head.
            rng = np.random.default_rng(self.config.get('augmentation_seed', 3701) + index)
            choice = rng.random()
            if choice < .1:
                sample['force'][:] = 0.
                sample['force_valid'][:] = False
            elif choice < .3:
                lag = float(rng.choice([.02, .04, .08, .12]))
                force, force_valid, dt = causal_history(times, episode['force'], now - lag, self.config)
                sample['force'], sample['force_valid'], sample['force_dt'] = force, force_valid, dt - lag
        return sample
