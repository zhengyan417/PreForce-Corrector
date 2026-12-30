"""Train predictive TD3+BC from versioned, outcome-labelled point replay."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path

import torch

from .learner import ACTION_DIM, PegObservation, ReplayTransition
from .rollout import RolloutDecision, AppliedCommand, TransitionOutcome, build_transition
from .v1_journal import (
    COMMAND_EVIDENCE, MUX_EVIDENCE, SCHEMA as V1_SCHEMA, validate_steps as validate_v1_steps,
)


def decision(row):
    fields = dict(row)
    fields["observation"] = PegObservation(**{
        k: v for k, v in fields["observation"].items() if k not in ("predictive", "legacy_22893")
    })
    return RolloutDecision(**fields)


def load_episodes(source, replay, *, require_v1=False, evidence_counts=None):
    completed = set()
    mux_receipts = set()
    intervals = defaultdict(list)
    count = 0
    for number, line in enumerate(source, 1):
        if not line.strip():
            continue
        episode = json.loads(line)
        schema = episode.get("schema")
        if schema is not None and schema != V1_SCHEMA:
            raise ValueError(f"Line {number}: unknown point journal schema {schema!r}")
        if "steps" not in episode:
            raise ValueError(f"Line {number}: expected a one-point journal")
        v1 = schema == V1_SCHEMA
        if require_v1 and not v1:
            raise ValueError(f"Line {number}: expected {V1_SCHEMA}")
        evidence = episode.get("evidence_mode", MUX_EVIDENCE) if v1 else "legacy_point"
        if v1:
            try:
                receipts = validate_v1_steps(episode)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Line {number}: invalid V1 provenance: {error}") from error
            if receipts & mux_receipts:
                raise ValueError(f"Line {number}: V1 mux receipt IDs repeat across segments")
        steps = episode["steps"]
        if not steps or steps[-1]["outcome"]["kind"] == "continue":
            raise ValueError(f"Line {number} must close its credited segment")
        decisions = [decision(record["decision"]) for record in steps]
        identities = {(d.episode_id, d.decision_id) for d in decisions}
        if (len({d.episode_id for d in decisions}) != 1 or len(identities) != len(steps)
                or identities & completed):
            raise ValueError(f"Line {number} repeats decision IDs or mixes episodes")
        transitions = []
        for i, step in enumerate(steps):
            point = decisions[i]
            outcome = TransitionOutcome(**step["outcome"])
            successor = decisions[i + 1] if outcome.kind == "continue" else None
            if evidence == COMMAND_EVIDENCE:
                observation = point.observation.as_tensors()
                commanded = torch.as_tensor(point.requested_target, dtype=torch.float32)
                if commanded.shape != (ACTION_DIM,) or not torch.isfinite(commanded).all():
                    raise ValueError(f"Line {number}: issued V1 target must be a finite {ACTION_DIM}D vector")
                grippers = commanded[[7, 15]]
                if ((grippers < 0) | (grippers > 1)).any():
                    raise ValueError(f"Line {number}: issued V1 grippers must be in [0, 1]")
                transitions.append(ReplayTransition(
                    observation, commanded, outcome.reward,
                    successor.observation if successor is not None else None,
                    successor is not None, 1.0,
                ))
            else:
                executed = AppliedCommand(**step["applied"])
                if successor is not None and executed.authority != steps[i + 1]["applied"]["authority"]:
                    raise ValueError(f"Line {number}: control source changed without a boundary")
                transitions.append(build_transition(point, executed, outcome, successor=successor,
                                                    allow_earlier_successor=v1))
        if v1:
            episode_intervals = intervals[decisions[0].episode_id]
            start_ns = (steps[0]["trace"]["issue_started_ns"] if evidence == COMMAND_EVIDENCE
                        else decisions[0].observed_ns)
            interval = (start_ns, outcome.boundary_ns)
            location = bisect_left(episode_intervals, interval)
            if ((location > 0 and episode_intervals[location - 1][1] > interval[0])
                    or (location < len(episode_intervals) and interval[1] > episode_intervals[location][0])):
                raise ValueError(f"Line {number}: overlapping V1 segments for the same episode")
            episode_intervals.insert(location, interval)
        for transition in transitions:
            replay.add(transition)
        completed.update(identities)
        if v1:
            mux_receipts.update(receipts)
        count += len(steps)
        if evidence_counts is not None:
            evidence_counts[evidence] += len(steps)
    return count


def main(argv=None, *, verified_initializer=None):
    from .predictive_train import train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--limits', type=Path, required=True, help='JSON array of 14 residual caps in radians')
    parser.add_argument('--output', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--predictive-init', type=Path, help='Compatible supervised force-surprise checkpoint')
    source.add_argument('--resume', type=Path, help='Predictive RL checkpoint')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--diffusion-steps', type=int,
                        help='Expected deployment diffusion steps; defaults to the installed runtime setting')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--critic-only', action='store_true')
    parser.add_argument('--allow-command-evidence', action='store_true', help='Allow software-issued targets (not mux receipts)')
    args = parser.parse_args(argv)
    if args.updates < 1 or args.batch_size < 1 or args.seed < 0 or args.output.exists():
        parser.error('Use positive update/batch counts, nonnegative seed, and a new output file')
    if args.diffusion_steps is not None and args.diffusion_steps < 1:
        parser.error('--diffusion-steps must be positive')
    if not args.critic_only and args.predictive_init:
        parser.error('Use --critic-only for initialization, then --resume for joint training')
    train(args, verified_initializer=verified_initializer)


if __name__ == '__main__':
    main()
