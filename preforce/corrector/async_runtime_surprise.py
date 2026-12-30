"""Numerical worker for force correction; no ROS, timing loop or robot operations."""
import threading

import numpy as np

from .legacy_data import causal_history, reference_segment
from .runtime_surprise import Corrector


def _reference_target(chunk, position):
    """Interpolate one target with the reference_segment dtype and endpoint rule."""
    left = min(int(position), min(chunk.config['execute_k'], len(chunk.actions))-1)
    right = min(left+1, min(chunk.config['execute_k'], len(chunk.actions))-1)
    fraction = np.asarray(position-left, dtype=chunk.actions.dtype)
    return chunk.actions[left]+fraction*(chunk.actions[right]-chunk.actions[left])


class AsyncCorrector:
    """Compute off the publishing thread, retaining only the latest pending input.

    begin/request/target use one monotonic clock. target returns one absolute
    16D target or None outside the current K-step execution window. Model errors,
    disabled correction and absent force return the original Baseline target.
    error exposes the last computation failure instead of hiding it.
    """

    def __init__(self, model):
        self.model = model
        self._condition = threading.Condition()
        self._chunk = self._pending = self._result = None
        self._revision = 0
        self._closed = self._busy = False
        self.error = None
        self._thread = threading.Thread(target=self._work, name='dm05-force-numeric', daemon=True)
        self._thread.start()

    def begin(self, actions, query_state, query_time, start_time):
        chunk = Corrector(self.model)
        chunk.begin(actions, query_state, query_time, start_time)
        with self._condition:
            if self._closed:
                raise RuntimeError('Force worker is closed')
            self._chunk = chunk
            self._pending = self._result = None
            self._revision += 1
            self.error = None

    def request(self, now, state, force_times, force_values, force_valid=None, enabled=True):
        times = np.array(force_times, dtype=np.float64, copy=True)
        values = np.array(force_values, dtype=np.float32, copy=True).reshape(-1, 12)
        validity = None if force_valid is None else np.array(force_valid, dtype=bool, copy=True)
        state = np.array(state, copy=True)
        with self._condition:
            if self._closed or self._chunk is None:
                raise RuntimeError('Begin a chunk on an open worker before requesting correction')
            chunk = self._chunk
            position = (now-chunk.start_time)*chunk.config['fps']
            if not np.isfinite(now):
                raise ValueError('Correction time must be finite')
            if position < 0 or position >= chunk.config['execute_k']:
                return
            present = enabled and causal_history(times, values, now, chunk.config, validity)[1].any()
            if not present:
                self._revision += 1  # Invalidate a computation already in flight, too.
                self._pending = self._result = None
                return
            self._pending = (chunk, self._revision, now, state, times, values, validity)
            self._condition.notify()

    def target(self, now):
        """Read the latest correction without waiting for model computation."""
        if not np.isfinite(now):
            raise ValueError('Target time must be finite')
        with self._condition:
            chunk, result = self._chunk, self._result
            revision = self._revision
            if self._closed or chunk is None:
                return None
        position = (now-chunk.start_time)*chunk.config['fps']
        if position < 0 or position >= chunk.config['execute_k']:
            return None
        row = _reference_target(chunk, position)
        if result is not None:
            computed_at, delta = result
            offset = (now-computed_at)*chunk.config['fps']
            if 0 <= offset < len(delta) and now-computed_at <= chunk.config.get('max_correction_age_s', .1):
                left = min(int(offset), len(delta)-1)
                right = min(left+1, len(delta)-1)
                correction = delta[left]+(delta[right]-delta[left])*(offset-left)
                row[chunk.config['joint_indices']] += correction
        with self._condition:
            if chunk is not self._chunk or self._closed:
                return None
            if revision != self._revision:
                return _reference_target(chunk, position)
            return row

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                request, self._pending = self._pending, None
                self._busy = True
            chunk, revision, now, state, times, values, validity = request
            result, error = None, None
            try:
                output = chunk.correct(now, state, times, values, validity)
                position = (now-chunk.start_time)*chunk.config['fps']
                original = reference_segment(chunk.actions, position, chunk.config)[0]
                joints = chunk.config['joint_indices']
                delta = (output['actions']-original)[output['valid']][:, joints]
                result = (now, delta)
            except Exception as exception:
                error = f'{type(exception).__name__}: {exception}'
            with self._condition:
                if chunk is self._chunk and revision == self._revision and not self._closed:
                    self._result, self.error = result, error
                self._busy = False
                self._condition.notify_all()

    def close(self):
        """Finish the current numerical call and join its worker; no hardware IO."""
        with self._condition:
            self._closed = True
            self._pending = self._result = None
            self._condition.notify_all()
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
