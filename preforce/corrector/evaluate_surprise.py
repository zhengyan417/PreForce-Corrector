"""Full validation replay with paired episode summaries and force interventions."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data_surprise import SurpriseDataset, verify_data, training_view_sha
from .runtime_surprise import load_adapter


@torch.inference_mode()
def score(model, dataset, device):
    totals = {}
    cursor = 0
    joints = model.config['joint_indices']
    for batch in DataLoader(dataset, batch_size=256):
        batch = {k: v.to(device) for k, v in batch.items()}
        prediction = model(batch)
        actions = prediction['actions']
        if not torch.isfinite(actions).all():
            raise ValueError('Nonfinite action in validation')
        if not torch.equal(actions[..., [7, 15]], batch['reference'][..., [7, 15]]):
            raise ValueError('Gripper changed')
        if (prediction['delta'].abs() > model.limit + 1e-6).any():
            raise ValueError('Residual limit violated')
        mask = batch['target_valid'][..., None] * batch['command_valid'][..., joints]
        axes = (1, 2)
        error = ((actions[..., joints] - batch['target'][..., joints]).abs() * mask).sum(axes)
        baseline = ((batch['reference'][..., joints] - batch['target'][..., joints]).abs() * mask).sum(axes)
        rows = torch.stack((error, baseline, mask.sum(axes)), -1).cpu().numpy()
        for i, row in enumerate(rows):
            episode = dataset.episode_id(cursor + i)
            totals.setdefault(episode, np.zeros(3, dtype=np.float64))
            totals[episode] += row
        cursor += len(rows)
    episodes = {str(ep): dict(mae_rad=float(row[0]/row[2]), baseline_mae_rad=float(row[1]/row[2]))
                for ep, row in totals.items() if row[2] > 0}
    return dict(episodes=episodes, episode_mean_mae_deg=float(np.degrees(np.mean([
        row['mae_rad'] for row in episodes.values()]))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['validation'], default='validation')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((args.data/'manifest.json').read_text())
    report = {'split': args.split, 'closed_loop_tested': False, 'test_used': False, 'runs': {}}
    cfg = None
    for seed in [7, 19, 41]:
        for mode in ['force', 'no-force']:
            path = args.output / f'{mode}-{seed}' / 'best.pt'
            model, state = load_adapter(path, args.device, manifest['baseline_identity'])
            if cfg is None:
                cfg = state['config']
                contract = verify_data(args.data, cfg)
            if state['data_sha256'] != contract or state['training_view_sha256'] != training_view_sha(manifest):
                raise ValueError('Training and evaluation identities differ')
            dataset = SurpriseDataset(args.data, args.split, state['config'])
            interventions = ['correct', 'lag', 'shuffle', 'mismatch', 'missing'] if mode == 'force' else ['correct']
            for intervention in interventions:
                dataset.intervention = intervention
                report['runs'][f'{mode}-{seed}/{intervention}'] = score(model, dataset, args.device)
            del model, dataset
    pairs = []
    for ep in report['runs']['force-7/correct']['episodes']:
        differences = []
        for seed in [7, 19, 41]:
            a = report['runs'][f'force-{seed}/correct']['episodes'][ep]['mae_rad']
            b = report['runs'][f'no-force-{seed}/correct']['episodes'][ep]['mae_rad']
            differences.append(a-b)
        pairs.append(np.mean(differences))
    values = np.asarray(pairs)
    rng = np.random.default_rng(174)
    draws = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(5000)])
    report['force_minus_no_force'] = dict(mean_rad=float(values.mean()),
        episode_bootstrap_95ci_rad=np.quantile(draws, [.025, .975]).tolist(),
        interpretation='Seed-averaged paired episode replay difference; negative favors live force. Not closed-loop evidence.')
    target = args.output/'validation-report.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(target)
    print(json.dumps({k:v for k,v in report.items() if k != 'runs'}), flush=True)


if __name__ == '__main__':
    main()
