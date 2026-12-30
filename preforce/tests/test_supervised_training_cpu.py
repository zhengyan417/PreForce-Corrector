"""Verify the supervised training entry point and cache contract on generated data."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from corrector.legacy_data import digest
from corrector.train_surprise import main


def test_supervised_trainer_saves_checkpoint_from_synthetic_cache(tmp_path, monkeypatch):
    root = tmp_path / 'cache'
    root.mkdir()
    config = dict(force_mean=[0.] * 12, force_scale=[1.] * 12, fps=50,
                  force_period_s=.005, history_points=40, execute_k=25, horizon=5,
                  joint_indices=[*range(7), *range(8, 15)], residual_limit_rad=[.01] * 14,
                  image_size=224, reference_clock='demonstration_phase',
                  phase_alignment='recorded_frame_indices')
    (root / 'config.json').write_text(json.dumps(config))
    times, force_times = np.arange(60) / 50, np.arange(240) * .005
    episodes, references = {}, []
    for i in (0, 1):
        episode, reference = f'episode-{i}.npz', f'reference-{i}.npz'
        np.savez(root / episode, times=times, force_times=force_times,
                 force=np.full((240, 12), i * .1, np.float32),
                 states=np.zeros((60, 16)), commands=np.zeros((60, 16)),
                 command_valid=np.ones((60, 16), bool), contact=np.zeros(240),
                 contact_valid=np.zeros(240, bool))
        np.savez(root / reference, actions=np.zeros((50, 16), np.float32),
                 query_state=np.zeros(16, np.float32))
        episodes[str(i)] = dict(path=episode, sha256=digest(root / episode))
        references.append(dict(path=reference, sha256=digest(root / reference), episode=i,
                               frame=15, query_time=float(times[15])))
    manifest = dict(synthetic=True, episodes=episodes, references=references,
                    reference_plan=references, splits=dict(train=[0], validation=[1], test=[]))
    (root / 'manifest.json').write_text(json.dumps(manifest))

    defaults = Path(__file__).resolve().parents[1] / 'corrector' / 'config_surprise_v1.json'
    recipe = json.loads(defaults.read_text())
    recipe.update(hidden_size=8, batch_size=2, updates_per_chunk=[0, 1], num_train_steps=1, save_steps=1)
    recipe_path, output = tmp_path / 'recipe.json', tmp_path / 'run'
    recipe_path.write_text(json.dumps(recipe))
    monkeypatch.setattr(sys, 'argv', ['train_surprise', '--data', str(root), '--config',
                                     str(recipe_path), '--output', str(output), '--device', 'cpu'])
    threads = torch.get_num_threads()
    try:
        main()
    finally:
        torch.set_num_threads(threads)
    saved = torch.load(output / 'checkpoint-1.pt', map_location='cpu', weights_only=True)
    assert saved['synthetic'] and saved['updates'] == 1
    assert saved['architecture'] == 'predictive_force_surprise_v1'
    assert (output / 'complete.json').is_file()
