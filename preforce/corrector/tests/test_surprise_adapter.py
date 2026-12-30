import json
from pathlib import Path

import torch

from corrector.model_surprise import PredictiveForceSurprise, objective


def cfg():
    return {
        'reference_clock': 'demonstration_phase', 'hidden_size': 32, 'force_mean': [0.0] * 12,
        'force_scale': [1.0] * 12, 'residual_limit_rad': [0.03] * 14, 'fps': 50,
        'horizon': 5, 'execute_k': 5, 'joint_indices': [0,1,2,3,4,5,6,8,9,10,11,12,13,14],
        'gate_enabled': True, 'free_zero_weight': .01, 'gate_loss_weight': .05,
        'residual_l2_weight': .001, 'smoothness_weight': .001,
        'prediction_weight': .05, 'confidence_weight': .01,
    }


def batch(n=2):
    c = cfg(); k = c['horizon']
    return {
        'force': torch.randn(n, 4, 12), 'force_valid': torch.ones(n, 4, 12, dtype=torch.bool),
        'force_dt': torch.arange(-3, 1, dtype=torch.float32).repeat(n, 1),
        'future_force': torch.randn(n, k, 12), 'future_force_valid': torch.ones(n, k, 12, dtype=torch.bool),
        'future_force_dt': torch.arange(k, dtype=torch.float32).repeat(n, 1) / 50,
        'state': torch.randn(n, 16), 'query_state': torch.randn(n, 16),
        'reference': torch.randn(n, k, 16), 'plan_reference': torch.randn(n, k, 16), 'execution_age': torch.zeros(n),
        'target_dt': torch.arange(k, dtype=torch.float32).repeat(n, 1) / 50,
        'target_valid': torch.ones(n, k, dtype=torch.bool), 'command_valid': torch.ones(n, k, 16, dtype=torch.bool),
        'target': torch.randn(n, k, 16), 'contact': torch.ones(n), 'contact_valid': torch.ones(n),
    }


def test_surprise_forward_shapes_and_objective():
    model = PredictiveForceSurprise(cfg(), use_force=True)
    out = model(batch())
    assert out['actions'].shape == (2, 5, 16)
    assert out['delta'].shape == (2, 5, 14)
    assert out['history_mean'].shape == (2, 4, 12)
    loss, _, metrics = objective(model, batch())
    assert torch.isfinite(loss)
    assert set(['prediction_nll', 'confidence_loss', 'confidence']).issubset(metrics)


def test_missing_force_exactly_falls_back():
    model = PredictiveForceSurprise(cfg(), use_force=True)
    data = batch()
    data['force_valid'].zero_()
    out = model(data)
    torch.testing.assert_close(out['actions'], data['reference'])


def test_no_force_control_keeps_reference_at_initialization():
    model = PredictiveForceSurprise(cfg(), use_force=False)
    data = batch()
    out = model(data)
    torch.testing.assert_close(out['actions'], data['reference'])


def test_future_force_is_not_an_input_to_forward():
    model = PredictiveForceSurprise(cfg(), use_force=True)
    data = batch()
    torch.nn.init.normal_(model.action_head[-1].weight)
    first = model(data)['actions']
    data['future_force'].normal_()
    data['future_force_valid'].fill_(True)
    second = model(data)['actions']
    torch.testing.assert_close(first, second)


def test_bounded_residual_and_gripper_invariance_with_active_head():
    model = PredictiveForceSurprise(cfg())
    torch.nn.init.normal_(model.action_head[-1].weight, std=2.)
    data = batch()
    out = model(data)
    assert out['delta'].abs().max() <= .03
    assert out['delta'].abs().max() > 0
    assert torch.equal(out['actions'][..., [7, 15]], data['reference'][..., [7, 15]])
    data['force_valid'].zero_()
    assert torch.equal(model(data)['actions'], data['reference'])


def test_expected_contact_is_independent_of_observation_and_current_state():
    model = PredictiveForceSurprise(cfg())
    data = batch()
    a = model(data)['history_mean']
    data['state'].normal_()
    data['force'].normal_()
    b = model(data)['history_mean']
    torch.testing.assert_close(a, b)


def test_cached_plan_matches_uncached_and_has_gradients():
    model = PredictiveForceSurprise(cfg())
    data = batch()
    code = model.encode_plan(data['plan_reference'], data['query_state'])
    torch.testing.assert_close(model(data)['actions'], model(data, code)['actions'])
    loss, _, _ = objective(model, data)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_future_history_timestamps_are_rejected():
    import pytest
    model = PredictiveForceSurprise(cfg())
    data = batch()
    data['force_dt'][:, -1] = .01
    with pytest.raises(ValueError, match='Future'):
        model(data)


def test_stale_force_falls_back_with_nonzero_action_head():
    model = PredictiveForceSurprise(cfg())
    torch.nn.init.normal_(model.action_head[-1].weight)
    data = batch()
    data['force_dt'] -= .2
    assert torch.equal(model(data)['actions'], data['reference'])


def test_dataset_future_targets_never_enter_history(tmp_path):
    import numpy as np
    from corrector.data_surprise import SurpriseDataset
    c = cfg()
    c.update(phase_alignment='recorded_frame_indices', history_points=4, force_period_s=.005,
             updates_per_chunk=[0, 1, 2], prediction_target_max_age_s=.01)
    times = np.arange(80) / 50
    force_times = np.arange(320) * .005
    force = np.repeat(force_times[:, None], 12, axis=1).astype(np.float32)
    np.savez(tmp_path/'episode.npz', times=times, force_times=force_times, force=force,
             states=np.zeros((80, 16)), commands=np.zeros((80, 16)),
             command_valid=np.ones((80, 16), bool), contact=np.zeros(320), contact_valid=np.zeros(320))
    np.savez(tmp_path/'reference.npz', actions=np.zeros((50, 16), np.float32), query_state=np.zeros(16))
    record = dict(path='reference.npz', frame=20, episode=1, query_time=float(times[20]))
    manifest = dict(splits={'train': [], 'validation': [1], 'test': []},
                    episodes={'1': dict(path='episode.npz')}, references=[record])
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    dataset = SurpriseDataset(tmp_path, 'validation', c)
    row = dataset.sample(0)
    assert (row['force_dt'] <= 0).all()
    assert row['future_force_valid'].all()
    assert row['future_force'][-1, 0] > row['force'][-1, 0]
    assert row['plan_reference'].shape == (5, 16)


def test_formal_budget_and_save_interval():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'config_surprise_v1.json').read_text())
    assert config['num_train_steps'] == 20000
    assert config['save_steps'] == 4000
    assert list(range(config['save_steps'], config['num_train_steps'] + 1, config['save_steps'])) == [4000,8000,12000,16000,20000]
