"""Bounded in-memory control evidence; no file, ROS or robot operations."""
from collections import deque
from copy import deepcopy
import math
from numbers import Integral, Real


def _json_safe(value):
    """Convert copied evidence to strict JSON, including optional NumPy values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [_json_safe(item) for item in value]
    # NumPy arrays/scalars implement tolist; importing NumPy is not necessary.
    if hasattr(value, 'tolist'):
        return _json_safe(value.tolist())
    return str(value)


class ControlTrace:
    """Keep recent client samples; publishing is not robot execution evidence."""

    def __init__(self, max_ticks=100):
        if isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks < 1:
            raise ValueError('Control trace needs a positive integer tick capacity')
        self._history = deque(maxlen=max_ticks)
        self._current = None
        self._pending_target = None
        self._tick_count = 0
        self._attempt_count = 0
        self._publish_count = 0
        self._last_published_target = None
        self._last_published_time = None
        self._latest_loop_snapshot = None
        self._latest_loop_snapshot_time = None

    def begin_tick(self, now, wall_time, tick_gap_s):
        self._tick_count += 1
        self._current = dict(tick=self._tick_count, time=now, wall_time=wall_time,
                             tick_gap_s=tick_gap_s, target_attempt=None,
                             target_published=False, target_published_time=None)
        self._history.append(self._current)
        self._pending_target = None

    def _require_tick(self):
        if self._current is None:
            raise RuntimeError('Call begin_tick before recording control evidence')

    def update(self, **fields):
        self._require_tick()
        self._current.update(deepcopy(fields))
        if 'robot_snapshot' in fields:
            self._latest_loop_snapshot = deepcopy(fields['robot_snapshot'])
            self._latest_loop_snapshot_time = self._current['time']

    def target_attempt(self, pose, now):
        self._require_tick()
        self._attempt_count += 1
        self._pending_target = dict(pose=deepcopy(pose), time=now)
        self._current.update(target_attempt=deepcopy(self._pending_target),
                             target_published=False, target_published_time=None)

    def target_published(self, now):
        self._require_tick()
        if self._pending_target is None:
            raise RuntimeError('No attempted target is awaiting publication evidence')
        self._publish_count += 1
        self._last_published_target = deepcopy(self._pending_target['pose'])
        self._last_published_time = now
        self._current.update(target_published=True, target_published_time=now)
        self._pending_target = None

    def failure(self, error, now, wall_time):
        """Return a detached JSON report, preserving the exact guard sample."""
        exact = getattr(error, 'robot_snapshot', None)
        report = dict(
            schema_version=1, time=now, wall_time=wall_time,
            error_type=type(error).__name__, error=str(error),
            robot_snapshot=deepcopy(exact),
            robot_snapshot_source='exception.robot_snapshot' if exact is not None else None,
            robot_state_reasons=deepcopy(getattr(error, 'reasons', ())),
            controller_error=getattr(error, 'controller_error', None),
            latest_loop_snapshot=deepcopy(self._latest_loop_snapshot),
            latest_loop_snapshot_source=(
                'control_loop.update(robot_snapshot)' if self._latest_loop_snapshot is not None else None),
            latest_loop_snapshot_time=self._latest_loop_snapshot_time,
            target_attempt_count=self._attempt_count,
            target_publish_count=self._publish_count,
            last_published_target=deepcopy(self._last_published_target),
            last_published_time=self._last_published_time,
            publication_semantics='publisher_returned_only; not_robot_acceptance_or_execution',
            tick_count=self._tick_count, history_max_ticks=self._history.maxlen,
            history=deepcopy(list(self._history)))
        return _json_safe(report)
