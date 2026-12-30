"""Run one V1 action window with causal, independently refreshed contact features."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread
from time import monotonic_ns, sleep

import numpy as np

from .observation import JOINT_INDICES, PegObservation


TICK_NS = 20_000_000
PUBLISH_NS = 5_000_000
SUBSTEPS = TICK_NS // PUBLISH_NS
EXECUTED_POINTS = 25
NS_PER_S = 1_000_000_000
JOINTS = list(JOINT_INDICES)
GRIPPERS = [7, 15]


@dataclass(frozen=True)
class SensorSample:
    """Latest causally paired dual-arm FK and wrench with source times.

    Source times and publisher deadlines share the local monotonic timebase.
    History is a causal grid ending at the wrench sample, with original source
    times in history_ns. The adapter owns coherent snapshots across callbacks.
    """

    fk: np.ndarray
    wrench: np.ndarray
    joint_ns: int
    wrench_ns: int
    authority: str | None
    wrench_history: np.ndarray | None = None
    history_ns: np.ndarray | None = None
    joint_state: np.ndarray | None = None
    force_times_ns: np.ndarray | None = None
    force_values: np.ndarray | None = None
    sampled_ns: int | None = None


@dataclass(frozen=True)
class Limits:
    max_joint_residual: float | np.ndarray
    max_joint_step: float | np.ndarray
    max_gripper_step: float | np.ndarray
    joint_age_ns: int = 30_000_000
    wrench_age_ns: int = 30_000_000
    token_age_ns: int = 100_000_000
    tick_lateness_ns: int = 2_000_000


@dataclass(frozen=True)
class Command:
    episode_id: str
    reference_id: str
    decision_id: str
    knot_index: int
    substep: int
    deadline_ns: int
    target: np.ndarray
    authority: str


@dataclass(frozen=True)
class RoundResult:
    issued: int
    reason: str
    started_ns: int | None
    ended_ns: int
    publication_pauses: int = 0
    publication_pause_ns: int = 0
    max_publication_pause_ns: int = 0


@dataclass(frozen=True)
class _Token:
    value: np.ndarray
    observed_ns: int
    joint_ns: int
    wrench_ns: int
    ready_ns: int

    @property
    def oldest_source_ns(self):
        return min(self.joint_ns, self.wrench_ns)


class _Pause(RuntimeError):
    pass


class AuthorityChanged(_Pause):
    """The live command transport's User selection was revoked."""

    def __init__(self):
        super().__init__('authority_changed')


class ObservationUnavailable(RuntimeError):
    """An observation could not be obtained safely; never use an old fallback."""


class StaleObservation(ObservationUnavailable):
    """A valid source is temporarily older than its freshness budget."""


class PublicationNotSent(TimeoutError):
    """The deadline expired before the adapter attempted any transport write."""


def _finite(value, shape):
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'expected finite array with shape {shape}')
    array.setflags(write=False)
    return array


def _bound(value, size):
    bound = _finite(np.broadcast_to(value, (size,)), (size,))
    if (bound < 0).any():
        raise ValueError('motion limits must be nonnegative')
    return bound


class RoundExecutor:
    """One active round at a time. Adapters, including hold, must be bounded.

    `sensor(False)` reads direct observations. `sensor(True)` also returns the
    fresh wrench history. An optional `status_sensor(False)` checks freshness
    during interpolation without building a reference input. Reads may be concurrent.
    `publish` must enforce
    the deadline and authority at the controller boundary. It reports transport
    errors by raising. With `resume_late_publications`, a late substep
    rebases the remaining time slots. Transport errors still invoke hold.
    With check_authority, the transport checks its own feedback before the
    round and at every write; observation snapshots do not arbitrate control.
    `on_event` runs after the timed window. Issued events are transport records.
    `endpoint_accepted`, when set, waits for the accepted endpoint and returns its
    monotonic timestamp. The following decision uses only post-acceptance samples.
    `snapshot_warning` reports sensor ages exceeding the configured limits.
    """

    def __init__(self, *, sensor, reference, actor, publish, hold, limits, on_event=None,
                 status_sensor=None, snapshot_warning=None, publication_warning=None, reference_warning=None,
                 check_authority=None,
                 clock_ns=None, sleep_fn=None, overlap_decisions=False, resume_late_publications=False,
                 endpoint_accepted=None, successor_timeout_s=.1, status_each_substep=True, use_context=True, require_wrench=True):
        self.sensor = sensor
        self.status_sensor = status_sensor or sensor
        self.reference = reference
        self.actor = actor
        self.publish = publish
        self.check_authority = check_authority
        self.hold = hold
        self.limits = limits
        self.on_event = on_event
        self.snapshot_warning = snapshot_warning
        self.publication_warning = publication_warning
        self.reference_warning = reference_warning
        self.overlap_decisions = overlap_decisions
        self.resume_late_publications = resume_late_publications
        if endpoint_accepted is not None and overlap_decisions:
            raise ValueError('Endpoint acceptance requires serial decisions')
        if not np.isfinite(successor_timeout_s) or successor_timeout_s <= 0:
            raise ValueError('Successor timeout must be positive and finite')
        self.endpoint_accepted = endpoint_accepted
        if type(status_each_substep) is not bool:
            raise ValueError('status_each_substep must be Boolean')
        self.status_each_substep = status_each_substep
        self.use_context = use_context
        self.require_wrench = require_wrench
        self.successor_timeout_ns = round(successor_timeout_s * NS_PER_S)
        self.clock = clock_ns or monotonic_ns
        self.sleep = sleep_fn or sleep
        self.residual = _bound(limits.max_joint_residual, 14)
        self.joint_step = _bound(limits.max_joint_step, 14)
        self.gripper_step = _bound(limits.max_gripper_step, 2)
        for age in (limits.joint_age_ns, limits.wrench_age_ns, limits.token_age_ns):
            if type(age) is not int or age <= 0:
                raise ValueError('freshness limits must be positive integer nanoseconds')
        if type(limits.tick_lateness_ns) is not int or not 0 <= limits.tick_lateness_ns < PUBLISH_NS:
            raise ValueError('publish tolerance must be shorter than one publish period')
        self._active = Lock()
        self._worker = None
        self._pending_decision = None

    def _warn_or_pause(self, reason):
        if self.snapshot_warning is None:
            raise _Pause(reason)
        self.snapshot_warning(reason)

    def _check_age(self, age_ns, max_age_ns, reason):
        if age_ns < 0:
            raise _Pause('future_sensor_time')
        if age_ns > max_age_ns:
            self._warn_or_pause(reason)

    def _fresh(self, sample, now, authority):
        if any(type(stamp) is not int for stamp in (sample.joint_ns, sample.wrench_ns)):
            raise _Pause('invalid_sensor_time')
        if self.check_authority is None and sample.authority != authority:
            raise _Pause('authority_changed')
        self._check_age(now - sample.joint_ns, self.limits.joint_age_ns, 'joint_stale')
        if self.require_wrench:
            self._check_age(now - sample.wrench_ns, self.limits.wrench_age_ns, 'wrench_stale')

    def _read(self, history, authority, *, status=False):
        sample = (self.status_sensor if status else self.sensor)(history)
        now = self.clock()
        self._fresh(sample, now, authority)
        observed = now if sample.sampled_ns is None else sample.sampled_ns
        if type(observed) is not int or not max(sample.joint_ns, sample.wrench_ns) <= observed <= now:
            raise _Pause('invalid_snapshot_time')
        return sample, observed

    def _read_with_stale_retry(self, history, authority, *, status=False):
        # Briefly tolerate publisher skew, but never return a stale snapshot.
        deadline = self.clock() + 15_000_000
        while True:
            try:
                return self._read(history, authority, status=status)
            except (StaleObservation, _Pause) as error:
                if isinstance(error, _Pause) and str(error) not in ('joint_stale', 'wrench_stale'):
                    raise
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise
                self.sleep(min(.001, remaining / NS_PER_S))

    def _history(self, sample):
        times = np.asarray(sample.history_ns)
        # The source for each 20 ms grid point must be available at that point.
        grid = sample.wrench_ns - np.arange(9, -1, -1) * TICK_NS
        if (times.shape != (10,) or times.dtype.kind not in 'iu'
                or (times[1:] < times[:-1]).any() or times[-1] != sample.wrench_ns
                or (times > grid).any()):
            raise _Pause('invalid_wrench_history')
        if (times < grid - self.limits.wrench_age_ns).any():
            if self.snapshot_warning is None:
                raise _Pause('invalid_wrench_history')
            self.snapshot_warning('wrench_history_stale')
        history = _finite(sample.wrench_history, (10, 12))
        if not np.array_equal(history[-1], sample.wrench):
            raise _Pause('wrench_history_latest_mismatch')
        return history

    def _target(self, observation, previous, *, grippers=None):
        base = observation.base_target
        if ((base[GRIPPERS] < 0) | (base[GRIPPERS] > 1)).any():
            raise _Pause('invalid_gripper_reference')
        target_grippers = base[GRIPPERS] if grippers is None else _finite(grippers, (2,))
        if ((target_grippers < 0) | (target_grippers > 1)).any():
            raise _Pause('invalid_gripper_command')
        actor_target = _finite(self.actor(observation), (16,))
        joint_min = previous[JOINTS] - self.joint_step
        joint_max = previous[JOINTS] + self.joint_step
        low = np.maximum(base[JOINTS] - self.residual, joint_min)
        high = np.minimum(base[JOINTS] + self.residual, joint_max)
        infeasible_joints = low > high
        grip_min = previous[GRIPPERS] - self.gripper_step
        grip_max = previous[GRIPPERS] + self.gripper_step
        infeasible_grippers = np.abs(target_grippers - previous[GRIPPERS]) > self.gripper_step
        if infeasible_joints.any() or infeasible_grippers.any():
            if self.reference_warning is None:
                raise _Pause('reference_step_exceeds_limits')
            # Follow an infeasible reference at the configured slew limit.
            # The Actor still sees the original reference.
            if infeasible_joints.any():
                self.reference_warning('joint_reference_slew')
                bridge = np.clip(base[JOINTS], joint_min, joint_max)
                low[infeasible_joints] = high[infeasible_joints] = bridge[infeasible_joints]
            if infeasible_grippers.any():
                self.reference_warning('gripper_reference_slew')
                target_grippers = np.clip(target_grippers, grip_min, grip_max)
        target = base.copy()
        target[GRIPPERS] = target_grippers
        target[JOINTS] = np.clip(actor_target[JOINTS], low, high)
        target.setflags(write=False)
        return target

    @staticmethod
    def _observation(sample, token, reference):
        return PegObservation(token.value, _finite(sample.fk, (14,)), _finite(sample.wrench, (12,)),
                              _finite(reference, (16,)))

    def _decision_observation(self, reference, index, nominal, sample, token, previous):
        obs = self._observation(sample, token, reference(index, nominal, sample))
        capture = getattr(reference, 'observation', None)
        return obs if capture is None else capture(obs, index, sample, previous)

    @staticmethod
    def _interpolant(previous, target, delta, substep):
        if substep == SUBSTEPS:
            return target
        command = previous + delta * (substep / SUBSTEPS)
        command.setflags(write=False)
        return command

    def _sleep_until(self, deadline):
        remaining = deadline - self.clock()
        if remaining > 0:
            self.sleep(remaining / NS_PER_S)

    def _wait_until(self, deadline):
        self._sleep_until(deadline)
        if not self.resume_late_publications and self.clock() > deadline + self.limits.tick_lateness_ns:
            self._publication_late('deadline_missed')

    def _publication_late(self, reason):
        if self.publication_warning is None:
            raise _Pause(reason)
        self.publication_warning(reason)

    def run(self, *, episode_id, reference_id, actions, encode, initial_target, authority, startup_timeout_s=2.0):
        """Execute indices 0..24 of one 50-point plan. Start after the first token."""
        actions = _finite(actions, (50, 16))
        initial_target = _finite(initial_target, (16,))
        if ((initial_target[GRIPPERS] < 0) | (initial_target[GRIPPERS] > 1)).any():
            raise ValueError('initial grippers must be normalized to [0,1]')
        if any(not isinstance(value, str) or not value.strip() for value in (episode_id, reference_id, authority)):
            raise ValueError('episode, reference and authority IDs are required')
        if not np.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
            raise ValueError('startup timeout must be positive and finite')
        if not self._active.acquire(blocking=False):
            raise RuntimeError('another V1 round is active')
        try:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError('previous context worker has yet to stop')
            if self._pending_decision is not None and not self._pending_decision.done():
                raise RuntimeError('previous action decision has yet to stop')
            return self._run(episode_id, reference_id, actions, encode, initial_target, authority, startup_timeout_s)
        finally:
            self._active.release()

    def _run(self, episode_id, reference_id, actions, encode, previous, authority, startup_timeout_s):
        condition = Condition()
        stop = Event()
        tokens = deque(maxlen=8)
        fault = None
        events = []
        active_index = None
        publication_pauses = []

        def resume_deadline(deadline, now, reason):
            delay = now - deadline
            if delay <= self.limits.tick_lateness_ns:
                return deadline
            publication_pauses.append(delay)
            if self.publication_warning is not None:
                self.publication_warning(reason)
            return now

        def encode_latest():
            nonlocal fault
            try:
                while not stop.is_set():
                    sample, observed = self._read_with_stale_retry(True, authority)
                    history = self._history(sample)
                    encoded = _finite(encode(_finite(sample.fk, (14,)), history), (1024,))
                    token = _Token(encoded, observed, sample.joint_ns, sample.wrench_ns, self.clock())
                    with condition:
                        tokens.append(token)
                        condition.notify()
            except Exception as error:
                with condition:
                    fault = error
                    condition.notify()

        def check_context_worker():
            if fault is not None:
                raise _Pause(f'context:{fault}') from fault

        def context_for(observed):
            if not self.use_context:
                return _Token(np.zeros(1024), observed, observed, observed, observed)
            with condition:
                check_context_worker()
                now = self.clock()
                stale = None
                for token in reversed(tokens):
                    if token.ready_ns > observed:
                        continue
                    age = now - token.oldest_source_ns
                    if 0 <= age <= self.limits.token_age_ns:
                        return token
                    if stale is None and age > self.limits.token_age_ns:
                        stale = token
                if stale is None and tokens and tokens[0].ready_ns > observed:
                    raise _Pause('noncausal_snapshot')
            if stale is None:
                raise _Pause('token_stale')
            self._warn_or_pause('token_stale')
            return stale

        def after_acceptance(applied_ns):
            timeout = self.clock() + self.successor_timeout_ns
            while True:
                sample, observed = self._read_with_stale_retry(False, authority)
                if min(sample.joint_ns, sample.wrench_ns) > applied_ns:
                    return sample, observed
                remaining = timeout - self.clock()
                if remaining <= 0:
                    raise _Pause('successor_snapshot_timeout')
                self.sleep(min(.001, remaining / NS_PER_S))

        def decide(index, last_target, action_input=None, applied_ns=None):
            decision_started = self.clock()
            if action_input is None:
                if applied_ns is None:
                    sample, observed = self._read_with_stale_retry(False, authority)
                else:
                    sample, observed = after_acceptance(applied_ns)
                token = context_for(observed)
            else:
                sample, observed, token = action_input
            observation = self._decision_observation(self.reference, index, actions[index], sample, token, last_target)
            target = self._target(observation, last_target)
            return sample, observed, token, observation, target, decision_started, self.clock()

        def admit(decision):
            sample, _, token, *_ = decision
            now = self.clock()
            self._fresh(sample, now, authority)
            self._check_age(now - token.oldest_source_ns, self.limits.token_age_ns, 'selected_token_stale')

        self._worker = Thread(target=encode_latest, name='dm05-v1-context', daemon=True)
        decision_pool = None
        self._pending_decision = None
        started = None
        issued = 0
        reason = 'completed'
        try:
            if self.check_authority is not None:
                self.check_authority()
            startup_deadline = self.clock() + round(startup_timeout_s * NS_PER_S)
            if self.use_context:
                self._worker.start()
                with condition:
                    ready = condition.wait_for(lambda: tokens or fault is not None, startup_timeout_s)
                    if not ready:
                        raise _Pause('first_token_timeout')
            # A shared sensor snapshot may predate even the first completed token.
            # Wait for the sensor publisher before arming, inside the startup budget.
            while True:
                sample, observed = self._read_with_stale_retry(False, authority)
                try:
                    token = context_for(observed)
                    break
                except _Pause as error:
                    remaining = startup_deadline - self.clock()
                    if str(error) != 'noncausal_snapshot' or remaining <= 0:
                        raise
                    self.sleep(min(.001, remaining / NS_PER_S))
            first_input = (sample, observed, token)
            if self.overlap_decisions:
                decision_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dm05-v1-decision')
                # Admit the first action before arming the fixed publication clock.
                first_decision = decision_pool.submit(decide, 0, previous, first_input).result()
            started = self.clock()
            clock_shift = 0
            applied_ns = None
            for index in range(EXECUTED_POINTS):
                active_index = index
                decision_id = f'{reference_id}:{index}'
                tick = started + index * TICK_NS + clock_shift
                if decision_pool is None:
                    decision = decide(index, previous, first_input if index == 0 else None, applied_ns)
                elif index == 0:
                    decision = first_decision
                else:
                    # Allow one point period for a decision already in flight during recovery.
                    decision_deadline = tick + PUBLISH_NS + self.limits.tick_lateness_ns
                    if self.resume_late_publications:
                        decision_deadline += TICK_NS
                    remaining = (decision_deadline - self.clock()) / NS_PER_S
                    try:
                        decision = self._pending_decision.result(timeout=max(0., remaining))
                    except FutureTimeout as error:
                        if self._pending_decision.done():
                            raise self._pending_decision.exception() or _Pause('decision_deadline_missed')
                        raise _Pause('decision_deadline_missed') from error
                recomputed = False
                try:
                    admit(decision)
                except _Pause as error:
                    if (decision_pool is None or not self.resume_late_publications
                            or str(error) not in {'joint_stale', 'wrench_stale', 'selected_token_stale'}):
                        raise
                    # The prefetched result has expired before first publication.
                    # Retry this index once with new input, never the old target.
                    if self.publication_warning is not None:
                        self.publication_warning(f'{error}: recomputing point {index} from fresh input')
                    decision = decide(index, previous)
                    admit(decision)
                    recomputed = True
                sample, observed, token, observation, target, decision_started, decision_ready = decision
                if recomputed or self.endpoint_accepted is not None:
                    rebased = resume_deadline(tick + PUBLISH_NS, self.clock(), 'successor_decision_late')
                    clock_shift += rebased - (tick + PUBLISH_NS)
                    tick = rebased - PUBLISH_NS
                delta = target - previous
                point_shift = 0
                # Start the next synchronous Actor immediately after the
                # current point is admitted. This gives it the full 20 ms
                # period instead of starting at the first 5 ms substep.
                if decision_pool is not None and index + 1 < EXECUTED_POINTS:
                    self._pending_decision = decision_pool.submit(decide, index + 1, target)
                for substep in range(1, SUBSTEPS + 1):
                    deadline = tick + substep * PUBLISH_NS + point_shift
                    self._wait_until(deadline)
                    if self.status_each_substep:
                        current, _ = self._read_with_stale_retry(False, authority, status=True)
                    with condition:
                        check_context_worker()
                    now = self.clock()
                    # The selected inputs still govern this point even if a newer token arrived.
                    if self.status_each_substep:
                        # Check the newest source at this publication substep;
                        # the Actor's selected observation was checked at the
                        # decision boundary and is intentionally held for this
                        # one 20 ms point.
                        self._fresh(current, now, authority)
                    interpolant = self._interpolant(previous, target, delta, substep)
                    now = self.clock()
                    if self.resume_late_publications:
                        resumed = resume_deadline(deadline, now, 'memory_publish_late')
                        point_shift += resumed - deadline
                        deadline = resumed
                    elif now > deadline + self.limits.tick_lateness_ns:
                        self._publication_late('memory_publish_late')
                        point_shift += now - deadline
                    while True:
                        command = Command(episode_id, reference_id, decision_id, index, substep, deadline,
                                          interpolant, authority)
                        try:
                            self.publish(command)
                            break
                        except PublicationNotSent:
                            if (not self.resume_late_publications
                                    or self.clock() <= deadline + self.limits.tick_lateness_ns):
                                raise
                            # Retry the same target only when the transport attempted no write.
                            if self.status_each_substep:
                                current, _ = self._read_with_stale_retry(False, authority, status=True)
                            with condition:
                                check_context_worker()
                            now = self.clock()
                            if self.status_each_substep:
                                self._fresh(current, now, authority)
                            point_shift += resume_deadline(deadline, now, 'transport_publish_late') - deadline
                            deadline = now
                    if substep == 1:
                        issue_started = now
                    if substep == SUBSTEPS:
                        endpoint_issue = now
                    returned = self.clock()
                    if self.resume_late_publications:
                        point_shift += resume_deadline(deadline, returned, 'publish_overrun') - deadline
                    elif returned > deadline + self.limits.tick_lateness_ns:
                        self._publication_late('publish_overrun')
                clock_shift += point_shift
                issued_at = self.clock()
                events.append({
                    'event': 'issued', 'episode_id': episode_id, 'reference_id': reference_id,
                    'decision_id': decision_id, 'knot_index': index, 'authority': authority,
                    'observed_ns': observed, 'token_observed_ns': token.observed_ns,
                    'token_joint_ns': token.joint_ns, 'token_wrench_ns': token.wrench_ns,
                    'token_ready_ns': token.ready_ns,
                    'joint_ns': sample.joint_ns, 'wrench_ns': sample.wrench_ns,
                    'decision_started_ns': decision_started, 'decision_ready_ns': decision_ready,
                    'issue_started_ns': issue_started, 'endpoint_issue_ns': endpoint_issue, 'issued_ns': issued_at,
                    'observation': observation, 'requested_target': target,
                })
                previous = target
                issued += 1
                if self.endpoint_accepted is not None:
                    applied_ns = self.endpoint_accepted(command)
                    if type(applied_ns) is not int or not endpoint_issue <= applied_ns <= self.clock():
                        raise _Pause('invalid_endpoint_acceptance_time')
        except Exception as error:
            reason = str(error) if isinstance(error, _Pause) else f'adapter_error:{error}'
            self.hold(reason, authority)
        except BaseException:
            reason = 'interrupted'
            self.hold(reason, authority)
            raise
        finally:
            ended = self.clock()
            stop.set()
            if decision_pool is not None:
                decision_pool.shutdown(wait=False, cancel_futures=True)
            if self.on_event is not None:
                try:
                    for event in events:
                        observation = event['observation']
                        record = getattr(observation, 'journal', None)
                        event['observation'] = record() if record is not None else {
                            name: getattr(observation, name).tolist() for name in ('token', 'fk', 'wrench', 'base_target')}
                        event['requested_target'] = event['requested_target'].tolist()
                        self.on_event(event)
                    if reason != 'completed':
                        self.on_event({'event': 'paused', 'episode_id': episode_id, 'reference_id': reference_id,
                                       'reason': reason, 'ended_ns': ended, 'issued': issued,
                                       'knot_index': active_index})
                except Exception as error:
                    if reason == 'completed':
                        reason = f'event_log_error:{error}'
                        self.hold(reason, authority)
                    else:
                        raise RuntimeError(f'{reason}; event_log_error:{error}') from error
            if self._worker.ident is not None:
                # Drain the last encode between completed rounds, after saving issued actions.
                self._worker.join(timeout=None if reason == 'completed' else 0.1)
        return RoundResult(issued, reason, started, ended, len(publication_pauses),
                           sum(publication_pauses), max(publication_pauses, default=0))
