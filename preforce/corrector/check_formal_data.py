"""Read-only full-cache and data-identity check for formal training."""
import argparse
import json
from pathlib import Path
from .data_surprise import SurpriseDataset, verify_data, training_view_sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--save', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data / 'manifest.json').read_text())
    config = json.loads((args.data / 'config.json').read_text())
    config.update(json.loads(args.config.read_text()))
    planned = {q['path'] for q in manifest['reference_plan']}
    cached = {q['path'] for q in manifest['references']}
    if not manifest.get('cache_complete_for_plan') or planned != cached:
        raise ValueError('Formal training requires the entire reference plan')
    if not manifest.get('baseline_identity'):
        raise ValueError('Frozen baseline identity missing')
    splits = [set(manifest['splits'][key]) for key in ['train', 'validation', 'test']]
    if any(splits[i] & splits[j] for i in range(3) for j in range(i)):
        raise ValueError('Episodes overlap across splits')
    contract = verify_data(args.data, config)
    datasets = {split: SurpriseDataset(args.data, split, config) for split in ['train', 'validation']}
    report = dict(data_sha256=contract, training_view_sha256=training_view_sha(manifest),
                  baseline_identity=manifest['baseline_identity'], reference_count=len(cached),
                  episodes={k: len(v) for k, v in manifest['splits'].items()},
                  samples={k: len(v) for k, v in datasets.items()},
                  num_train_steps=config['num_train_steps'], save_steps=config['save_steps'], offsets=config['updates_per_chunk'],
                  architecture=config['architecture'], source_groups=manifest.get('source_groups'),
                  split_method=manifest.get('split_method'),
                  steps_per_run=config['num_train_steps'], batches_per_epoch=len(datasets['train']) // (config['batch_size'] * config['training_world_size']))
    if not report['steps_per_run'] or not report['samples']['validation']:
        raise ValueError('Insufficient full-data training or validation labels')
    args.save.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
