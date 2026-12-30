"""Train predictive force-surprise adapters to an explicit optimizer-step budget."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from .data_surprise import SurpriseDataset, digest, training_view_sha, verify_data
from .model_surprise import PredictiveForceSurprise, objective


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_torch_save(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validation(model, loader, device):
    model.eval()
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        result = model(batch)
        joint = model.config['joint_indices']
        mask = batch['target_valid'][..., None] * batch['command_valid'][..., joint]
        error = (result['actions'][..., joint] - batch['target'][..., joint]).abs()
        sums += torch.stack(((error * mask).sum(), mask.sum(), result['confidence'].sum(),
                              error.new_tensor(len(error)))).double()
    if dist.is_initialized():
        dist.all_reduce(sums)
    if sums[1] == 0:
        raise ValueError('Validation has no genuine command labels')
    return {'validation_mae_rad': float(sums[0] / sums[1]),
            'validation_confidence': float(sums[2] / sums[3].clamp_min(1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--no-force', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    world, rank, local = (int(os.environ.get(k, default)) for k, default in
                          [('WORLD_SIZE', '1'), ('RANK', '0'), ('LOCAL_RANK', '0')])
    device = torch.device('cuda', local) if args.device == 'cuda' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=10))
    torch.manual_seed(args.seed)
    cfg = json.loads((args.data / 'config.json').read_text())
    cfg.update(json.loads(args.config.read_text()))
    metadata = json.loads((args.data / 'manifest.json').read_text())
    if device.type == 'cuda':
        if world != 8 or cfg['batch_size'] != 48 or 'H800' not in torch.cuda.get_device_name(local):
            raise ValueError('Formal run requires eight H800 devices and per-device batch 48')
    elif not metadata.get('synthetic', False):
        raise ValueError('CPU optimizer execution is reserved for synthetic test fixtures')
    cfg['candidate_acceptance'] = False
    holder = [verify_data(args.data, cfg) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(holder, src=0)
    data_sha = holder[0]
    view_sha = training_view_sha(metadata)
    train = SurpriseDataset(args.data, 'train', cfg)
    val = SurpriseDataset(args.data, 'validation', cfg)
    model = PredictiveForceSurprise(cfg, use_force=not args.no_force).to(device)
    wrapped = DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None) if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(args.seed + rank)
    updates, first_epoch, start_batch, best = 0, 0, 0, float('inf')
    target_steps, save_steps = cfg['num_train_steps'], cfg['save_steps']
    if target_steps <= 0 or save_steps <= 0:
        raise ValueError('Step budget and save interval must be positive')
    if args.resume:
        if args.resume.resolve().parent != args.output.resolve():
            raise ValueError('Resume must use the original output directory')
        state = torch.load(args.resume, map_location='cpu', weights_only=True)
        if (state['config'] != cfg or state['data_sha256'] != data_sha or
                state['seed'] != args.seed or state['world_size'] != world or
                state['training_view_sha256'] != view_sha or state['use_force'] != model.use_force or
                state.get('architecture') != model.architecture):
            raise ValueError('Resume identity/config/world-size mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        rng = state['rank_rng'][rank]
        torch.set_rng_state(rng['torch'])
        generator.set_state(rng['loader'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(rng['cuda'], device)
        updates, first_epoch, start_batch, best = state['updates'], state['next_epoch'], state['next_batch'], state['best']
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    if world > 1:
        dist.barrier()
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(train, batch_size=cfg['batch_size'], sampler=sampler, generator=generator, drop_last=True)
    val_loader = DataLoader(Subset(val, list(range(rank, len(val), world))), batch_size=cfg['batch_size'],
                            generator=torch.Generator().manual_seed(0))
    if not len(loader) or not len(val):
        raise ValueError('Empty full global batch or validation split')
    if rank == 0:
        print(json.dumps(dict(event='training_start', train_samples=len(train), validation_samples=len(val),
            global_batch=world*cfg['batch_size'], num_train_steps=target_steps, save_steps=save_steps,
            seed=args.seed, use_force=model.use_force, resumed_step=updates)), flush=True)
    started = time.perf_counter()
    # The budget is optimizer steps. Continue through as many complete epochs as needed.
    epochs_needed = math.ceil(target_steps / len(loader))
    for epoch in range(first_epoch, epochs_needed):
        if updates >= target_steps:
            break
        wrapped.train()
        sampler.set_epoch(epoch)
        generator.manual_seed(args.seed + rank + epoch * world)
        for batch_index, batch in enumerate(loader):
            if epoch == first_epoch and batch_index < start_batch:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _, metrics = objective(wrapped, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if updates % 50 == 0 or updates == 1:
                names = sorted(metrics)
                packed = torch.stack([metrics[n] for n in names] + [loss.detach(), norm.detach()])
                if world > 1:
                    dist.all_reduce(packed)
                packed /= world
                if rank == 0:
                    report = dict(step=updates, epoch=epoch, seconds=time.perf_counter()-started,
                                  **dict(zip(names + ['loss', 'grad_norm'], packed.tolist())))
                    with (args.output/'training.jsonl').open('a') as stream:
                        stream.write(json.dumps(report, allow_nan=False) + '\n')
                    print(json.dumps(report, allow_nan=False), flush=True)
            if updates % save_steps == 0 or updates == target_steps:
                scores = validation(model, val_loader, device)
                improved = scores['validation_mae_rad'] < best
                best = min(best, scores['validation_mae_rad'])
                rng = {'torch': torch.get_rng_state(), 'loader': generator.get_state()}
                if device.type == 'cuda':
                    rng['cuda'] = torch.cuda.get_rng_state(device).cpu()
                gathered = [None] * world
                if world > 1:
                    dist.all_gather_object(gathered, rng)
                else:
                    gathered[0] = rng
                if rank == 0:
                    next_epoch = epoch + 1 if batch_index + 1 == len(loader) else epoch
                    next_batch = 0 if batch_index + 1 == len(loader) else batch_index + 1
                    state = dict(architecture=model.architecture, model=model.state_dict(), config=cfg,
                        optimizer=optimizer.state_dict(), rank_rng=gathered, world_size=world,
                        baseline_identity=metadata.get('baseline_identity'), data_sha256=data_sha,
                        training_view_sha256=view_sha, manifest_snapshot_sha256=digest(args.data/'manifest.json'),
                        updates=updates, next_epoch=next_epoch, next_batch=next_batch, best=best,
                        epoch=epoch, seed=args.seed, use_force=model.use_force,
                        training=dict(per_device_batch=cfg['batch_size'], global_batch=cfg['batch_size']*world,
                                      gradient_accumulation=1, num_train_steps=target_steps, save_steps=save_steps),
                        candidate_acceptance=False, synthetic=metadata.get('synthetic', False))
                    atomic_torch_save(args.output/f'checkpoint-{updates}.pt', state)
                    atomic_torch_save(args.output/'last.pt', state)
                    if improved:
                        atomic_torch_save(args.output/'best.pt', state)
                    with (args.output/'validation.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=updates, **scores)) + '\n')
                    print(json.dumps(dict(event='checkpoint_saved', step=updates, **scores)), flush=True)
                if world > 1:
                    dist.barrier()
                wrapped.train()
            if updates >= target_steps:
                break
    if updates != target_steps:
        raise RuntimeError(f'Incomplete step budget: {updates}/{target_steps}')
    if rank == 0:
        atomic_json(args.output/'complete.json', dict(updates=updates, architecture=model.architecture,
                    save_steps=save_steps, data_sha256=data_sha, use_force=model.use_force))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
