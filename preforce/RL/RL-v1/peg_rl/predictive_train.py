"""Predictive point replay, validated against the existing V1/V2 outcome evidence."""
from collections import Counter
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
import torch

from .learner import ReplayBuffer
from .predictive_actor import JOINTS, PredictiveForceSurprise
from .predictive_learner import PredictiveTD3BC
from .predictive_runtime import EXTRA_FIELDS, SCHEMA, SYNC_RESIDUAL_CAP, digest, tensor_batch, validate_initializer


def read_replay(lines, *, allow_command_evidence):
    from .train_journal import load_episodes

    steps, checked, contract, counts = [], [], None, Counter()
    for line in lines:
        if not line.strip():
            continue
        segment = json.loads(line)
        for i, step in enumerate(segment['steps']):
            raw = step['decision']['observation']
            predictive = raw.pop('predictive', None)
            if predictive is None or predictive.get('schema') != SCHEMA:
                raise ValueError('Old RL journal lacks the predictive observation; recollect with the new entry point')
            incoming = predictive['contract']
            if not isinstance(incoming, dict) or set(incoming) != {'runtime', 'joint_step_rad'}:
                raise ValueError('Invalid predictive deployment contract')
            if contract is None:
                contract = incoming
            if incoming != contract:
                raise ValueError('Do not mix models, contact encoders or slew caps in one replay')
            observation = raw | {key: predictive[key] for key in EXTRA_FIELDS}
            if not np.isclose(observation['execution_age'], step['trace']['knot_index'] / 50., atol=1.e-7):
                raise ValueError('Predictive phase differs from the issued knot')
            # Old converter validates raw target fields and source evidence. Keep
            # validated replay order; reward/boundary and actual cmd come from it.
            steps.append(observation)
        checked.append(json.dumps(segment, allow_nan=False))
    if not steps:
        raise ValueError('Predictive replay is empty')
    buffer = ReplayBuffer(len(steps))
    load_episodes(checked, buffer, require_v1=True, evidence_counts=counts)
    if counts['command'] and not allow_command_evidence:
        raise ValueError('Use mux receipts or explicitly opt in with --allow-command-evidence')
    # The validator keeps action provenance. The PDF loss uses all admitted replay actions.
    # The replay ring keeps input order here: capacity equals the row count.
    entries = buffer._data
    for start in range(0, len(steps), 256):
        tensor_batch(steps[start:start + 256])
    return steps, entries, contract, dict(counts)


def sample_replay(rows, transitions, indices, device):
    selected = [transitions[i] for i in indices]
    obs = tensor_batch([rows[i] for i in indices], device)
    next_obs = tensor_batch([rows[i + int(t.bootstrap)] for i, t in zip(indices, selected, strict=True)], device)
    command = torch.stack([t.applied_target[list(JOINTS)] for t in selected]).to(device)
    return (obs, command, torch.tensor([t.reward for t in selected], device=device),
            torch.tensor([t.bootstrap for t in selected], device=device), next_obs)


def validate_training_runtime(root, contract, diffusion_steps=None):
    from RL.runtime_config import runtime_options
    from .predictive_runtime import runtime_id

    options = runtime_options(root)
    if diffusion_steps is not None:
        options['diffusion_steps'] = diffusion_steps
    if contract['runtime'] != runtime_id(options):
        raise ValueError('Journal does not match the configured VLA/contact encoder or diffusion steps')
    return options


@dataclass(frozen=True)
class VerifiedInitializer:
    path: Path
    checkpoint: Path
    seed: dict
    sha: str

    @classmethod
    def load(cls, path, checkpoint):
        sha = digest(path)
        seed = torch.load(path, map_location='cpu', weights_only=True)
        if seed.get('architecture') != 'predictive_force_surprise_v1' or seed.get('use_force') is not True:
            raise ValueError('Requires a supervised predictive-force initializer')
        validate_initializer(seed, checkpoint)
        if digest(path) != sha:
            raise ValueError('Supervised initializer changed during verification')
        return cls(path.resolve(), checkpoint.resolve(), seed, sha)


def train(args, *, verified_initializer=None):
    torch.set_num_threads(1)
    data_sha = digest(args.journal)
    with args.journal.open(encoding='utf-8') as stream:
        rows, transitions, contract, evidence = read_replay(stream, allow_command_evidence=args.allow_command_evidence)
    if len(rows) < args.batch_size:
        raise ValueError(f'Need {args.batch_size} transitions, found {len(rows)}')
    limits = np.asarray(json.loads(args.limits.read_text(encoding='utf-8')), dtype=np.float32)
    if limits.shape != (14,) or not np.isfinite(limits).all() or not ((limits > 0) & (limits <= SYNC_RESIDUAL_CAP)).all():
        raise ValueError(f'Synchronous predictive contract requires 14 residual limits in (0, {SYNC_RESIDUAL_CAP}] rad')
    generator = random.Random(args.seed)
    torch.manual_seed(args.seed)
    options = validate_training_runtime(args.root.resolve(), contract, args.diffusion_steps)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if checkpoint.get('architecture') != PredictiveForceSurprise.architecture:
            raise ValueError('Legacy RL checkpoints cannot resume the predictive actor')
        config = checkpoint['actor_config']
        if checkpoint['contract'] != contract or config['residual_limit_rad'] != limits.tolist():
            raise ValueError('Replay deployment contract or residual limits differ from resume checkpoint')
        learner = PredictiveTD3BC(config, contract['joint_step_rad'], device=args.device, **checkpoint['learner']['recipe'])
        learner.load_state_dict(checkpoint['learner'])
        if args.critic_only and learner.actor_updates:
            raise ValueError('Critic-only warmup requires a checkpoint with no Actor updates')
        generator.setstate(checkpoint['replay_rng'])
        torch.random.set_rng_state(checkpoint['cpu_rng'])
        if learner.device.type == 'cuda' and checkpoint.get('device_rng') is not None:
            torch.cuda.set_rng_state(checkpoint['device_rng'], learner.device)
        seed_id = checkpoint['initializer_sha256']
    else:
        initializer = verified_initializer or VerifiedInitializer.load(args.predictive_init, options['checkpoint'])
        if initializer.path != args.predictive_init.resolve() or initializer.checkpoint != options['checkpoint'].resolve():
            raise ValueError('Verified initializer belongs to a different deployment')
        config = deepcopy(initializer.seed['config'])
        config['residual_limit_rad'] = limits.tolist()
        learner = PredictiveTD3BC(config, contract['joint_step_rad'], device=args.device)
        learner.init_supervised(initializer.seed)
        seed_id = initializer.sha
    if not args.critic_only and (not args.resume or learner.updates < learner.config['policy_delay']):
        raise ValueError('Joint training requires a predictive Critic warmup checkpoint')
    if not args.critic_only and args.updates < learner.config['policy_delay'] - learner.updates % learner.config['policy_delay']:
        raise ValueError('Joint phase does not include a scheduled Actor update')
    for _ in range(args.updates):
        indices = generator.sample(range(len(rows)), args.batch_size)
        metrics = learner.step(*sample_replay(rows, transitions, indices, learner.device), update_actor=not args.critic_only)
    if digest(args.journal) != data_sha:
        raise ValueError('Journal changed during training; not writing checkpoint')
    out = args.output
    temporary = out.with_name(f'.{out.name}.{uuid4().hex}.tmp')
    try:
        torch.save(dict(architecture=PredictiveForceSurprise.architecture, actor_config=config, contract=contract,
                        joint_step=contract['joint_step_rad'], horizon=1, actor_updates=learner.actor_updates,
                        initializer_sha256=seed_id, journal_sha256=data_sha, evidence_counts=evidence,
                        learner=learner.state_dict(), replay_rng=generator.getstate(), cpu_rng=torch.random.get_rng_state(),
                        device_rng=torch.cuda.get_rng_state(learner.device) if learner.device.type == 'cuda' else None), temporary)
        out.hardlink_to(temporary)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()
    print(json.dumps(dict(transitions_read=len(rows), critic_updates=learner.updates,
                          actor_updates=learner.actor_updates, evidence_counts=evidence, **metrics), allow_nan=False))
