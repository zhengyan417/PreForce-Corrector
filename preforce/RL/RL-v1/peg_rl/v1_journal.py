"""Validate provenance for V1 point decisions in a recorded training journal."""
from math import isfinite

from .v1_execution import EXECUTED_POINTS, TICK_NS


SCHEMA = "peg_rl_v1"
CLOCK = "monotonic_ns"
OBS_TIMES = ("token_observed_ns", "joint_ns", "wrench_ns")
TOKEN_SOURCE_TIMES = ("token_joint_ns", "token_wrench_ns")
IDENTITY_FIELDS = ("episode_id", "decision_id")
POINT_FIELDS = ("reference_id", "knot_index")
TIMING_FIELDS = (*OBS_TIMES, *TOKEN_SOURCE_TIMES, "issue_started_ns", "endpoint_issue_ns", "issued_ns")
ACK_FIELDS = (*IDENTITY_FIELDS, "applied_ns", "joints", "grippers", "authority")
DECISION_FIELDS = (*IDENTITY_FIELDS, "observed_ns", "observation", "requested_target")
TERMINAL_REWARDS = {"success": 1.0, "failure": -1.0, "intervention": -1.0}
MUX_EVIDENCE = "mux"
COMMAND_EVIDENCE = "command"
COMMAND_AUTHORITIES = frozenset({"policy", "User"})


def clock_time(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def evidence_id(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def command_continuation(previous, current):
    """Use the observed overlap of adjacent issued points, bounded by one nominal point."""
    return (
        all(previous[name] == current[name] for name in ("episode_id", "authority", "reference_id"))
        and current["knot_index"] == previous["knot_index"] + 1
        and max(previous["issue_started_ns"] + 1, previous["issued_ns"] - TICK_NS) <= current["observed_ns"]
        <= current["issue_started_ns"]
        and previous["issued_ns"] <= current["issue_started_ns"]
    )


def command_before_boundary(trace, boundary, *, continuing=False):
    return trace['issued_ns'] <= boundary and (trace['endpoint_issue_ns'] < boundary or continuing)


def validate_steps(episode):
    if episode.get("clock") != CLOCK:
        raise ValueError("V1 decisions, evidence and outcomes require one monotonic clock")
    evidence_mode = episode.get("evidence_mode", MUX_EVIDENCE)
    if evidence_mode not in (MUX_EVIDENCE, COMMAND_EVIDENCE):
        raise ValueError("V1 evidence_mode must be mux or command")
    command_only = evidence_mode == COMMAND_EVIDENCE
    receipt_ids = set()
    previous = None
    for step in episode["steps"]:
        decision, trace, outcome = (step[key] for key in ("decision", "trace", "outcome"))
        for name in IDENTITY_FIELDS:
            evidence_id(decision[name], name)
            if decision[name] != outcome[name]:
                raise ValueError("V1 decision and outcome identity must match")
        evidence_id(trace["reference_id"], "reference_id")
        index = clock_time(trace["knot_index"], "knot_index")
        if index >= EXECUTED_POINTS:
            raise ValueError(f"V1 knot_index must be between 0 and {EXECUTED_POINTS - 1}")
        observed = clock_time(decision["observed_ns"], "observed_ns")
        started = clock_time(trace["issue_started_ns"], "issue_started_ns")
        endpoint = clock_time(trace["endpoint_issue_ns"], "endpoint_issue_ns")
        issued = clock_time(trace["issued_ns"], "issued_ns")
        boundary = clock_time(outcome["boundary_ns"], "boundary_ns")
        if command_only:
            if "mux" in step or "applied" in step or trace["authority"] not in COMMAND_AUTHORITIES:
                raise ValueError("V1 command-only evidence requires a completed policy issue and no mux record")
            acknowledged = None
        else:
            mux, applied = step["mux"], step["applied"]
            receipt_id = evidence_id(mux["receipt_id"], "receipt_id")
            if (trace["reference_id"], index) != (mux["reference_id"], clock_time(mux["knot_index"], "mux knot_index")):
                raise ValueError("V1 mux evidence must match the issued reference and knot")
            if trace["authority"] != applied["authority"]:
                raise ValueError("V1 issued and mux authority must match")
            if receipt_id in receipt_ids:
                raise ValueError("V1 mux receipt IDs must be unique")
            receipt_ids.add(receipt_id)
            acknowledged = clock_time(applied["applied_ns"], "applied_ns")
        kind = outcome["kind"]
        # Consecutive software writes can share one monotonic clock reading.
        if command_only:
            issue_before_boundary = command_before_boundary(
                trace, boundary, continuing=kind in ("continue", "truncated"))
        else:
            issue_before_boundary = issued < boundary
        if not (
            all(clock_time(trace[name], name) <= observed for name in OBS_TIMES)
            and all(clock_time(trace[name], name) <= trace["token_observed_ns"] for name in TOKEN_SOURCE_TIMES)
            and observed <= started <= endpoint <= issued and issue_before_boundary
            and (acknowledged is None or endpoint <= acknowledged < boundary)
        ):
            raise ValueError("V1 observation, issue and evidence times must be causal and precede the boundary")
        reward = outcome["reward"]
        if type(reward) not in (int, float) or not isfinite(reward):
            raise ValueError("V1 reward must be finite and numeric")
        if kind in TERMINAL_REWARDS and reward != TERMINAL_REWARDS[kind]:
            raise ValueError("V1 terminal reward must match its recorded result")
        if kind not in ("continue", "success", "failure", "intervention", "truncated"):
            raise ValueError("V1 outcome kind is invalid")
        if command_only and outcome.get("bc_confirmed", False) is not False:
            raise ValueError("V1 command-only evidence cannot confirm human correction")
        if previous is not None:
            prior_decision, prior_trace, prior_ack, prior_outcome = previous
            if prior_outcome["kind"] != "continue" or prior_trace["authority"] != trace["authority"]:
                raise ValueError("V1 control source or termination requires a separate segment")
            if trace["reference_id"] != prior_trace["reference_id"] or index != prior_trace["knot_index"] + 1:
                raise ValueError("V1 continuing decisions must use consecutive knots of the same reference")
            handoff = prior_outcome["boundary_ns"]
            if command_only:
                if not (observed <= handoff <= started and command_continuation(prior_decision | prior_trace, decision | trace)):
                    raise ValueError("V1 command-only successor must be adjacent with at most one point of observation overlap")
            elif not prior_ack < observed <= handoff <= started:
                raise ValueError("V1 successor must observe the previous applied command before handoff")
        previous = (decision, trace, acknowledged, outcome)
    return receipt_ids
