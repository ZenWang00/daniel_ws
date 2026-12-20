"""Only in-memory records and synthetic state; no devices or ROS required."""
import json

import numpy as np
import pytest

from cups.control_diagnostics import ControlTrace
from cups.robot import RobotStateError


def report(trace, error=None):
    return trace.failure(error or RuntimeError('test failure'), 99., 1797787236.)


def test_startup_failure_has_no_invented_loop_or_publication_evidence():
    trace = ControlTrace()
    value = report(trace)
    assert value['schema_version'] == 1
    assert value['time'] == 99.
    assert value['wall_time'] == 1797787236.
    assert value['error_type'] == 'RuntimeError'
    assert value['error'] == 'test failure'
    assert value['history'] == []
    assert value['robot_snapshot'] is None
    assert value['robot_snapshot_source'] is None
    assert value['latest_loop_snapshot'] is None
    assert value['latest_loop_snapshot_source'] is None
    assert value['last_published_target'] is None
    assert value['last_published_time'] is None
    assert value['target_attempt_count'] == value['target_publish_count'] == 0


def test_history_is_bounded_but_counts_and_last_publication_survive_eviction():
    trace = ControlTrace(max_ticks=2)
    trace.begin_tick(1., 101., None)
    trace.target_attempt([.4, 0., .3, 0., 0., 0., 1.], 1.001)
    trace.target_published(1.002)
    for tick in range(2, 6):
        trace.begin_tick(float(tick), 100.+tick, .02)
        trace.target_attempt([tick], float(tick)+.001)
    value = report(trace)
    assert [item['tick'] for item in value['history']] == [4, 5]
    assert value['history_max_ticks'] == 2 and value['tick_count'] == 5
    assert value['target_attempt_count'] == 5
    assert value['target_publish_count'] == 1
    assert value['last_published_target'] == [.4, 0., .3, 0., 0., 0., 1.]
    assert value['last_published_time'] == 1.002
    assert 'not_robot_acceptance_or_execution' in value['publication_semantics']


def test_input_updates_attempts_and_returned_reports_are_detached():
    trace = ControlTrace()
    trace.begin_tick(1., 100., .02)
    snapshot = {'q': np.arange(7.), 'errors': [], 'source_stamp': {'sec': 100, 'nanosec': 5}}
    inputs = {'stick': np.array([.1, .2]), 'a_pressed': False}
    trace.update(robot_snapshot=snapshot, input=inputs)
    pose = np.array([.4, 0., .3, 0., 0., 0., 1.])
    trace.target_attempt(pose, 1.001)
    pose[0] = 9.
    snapshot['q'][0] = 99.
    snapshot['errors'].append('changed')
    snapshot['source_stamp']['sec'] = -1
    inputs['stick'][0] = 7.
    trace.target_published(1.002)
    first = report(trace)
    assert first['latest_loop_snapshot']['q'][0] == 0.
    assert first['latest_loop_snapshot']['errors'] == []
    assert first['latest_loop_snapshot']['source_stamp']['sec'] == 100
    assert first['history'][0]['input']['stick'] == [.1, .2]
    assert first['history'][0]['target_attempt']['pose'][0] == .4
    assert first['last_published_target'][0] == .4
    first['last_published_target'][0] = -5.
    first['history'][0]['robot_snapshot']['q'][0] = -5.
    first['latest_loop_snapshot']['errors'].append('mutated report')
    second = report(trace)
    assert second['last_published_target'][0] == .4
    assert second['history'][0]['robot_snapshot']['q'][0] == 0.
    assert second['latest_loop_snapshot']['errors'] == []


def test_exact_error_sample_is_distinct_from_earlier_loop_snapshot():
    trace = ControlTrace()
    trace.begin_tick(1., 100., .02)
    loop_state = dict(age=.001, robot_mode=2, errors=[], received_at=.999)
    trace.update(robot_snapshot=loop_state)
    exact = dict(age=.002, robot_mode=4, errors=['communication_constraints_violation'], received_at=1.01)
    error = RobotStateError(exact, ('robot_errors', 'mode_not_ready'))
    value = report(trace, error)
    assert value['robot_snapshot'] == exact
    assert value['robot_snapshot_source'] == 'exception.robot_snapshot'
    assert value['robot_state_reasons'] == ['robot_errors', 'mode_not_ready']
    assert value['latest_loop_snapshot'] == loop_state
    assert value['latest_loop_snapshot_source'] == 'control_loop.update(robot_snapshot)'
    assert value['latest_loop_snapshot_time'] == 1.
    value['robot_snapshot']['errors'].clear()
    assert error.robot_snapshot['errors'] == ['communication_constraints_violation']


def test_failed_attempt_does_not_overwrite_last_published_target():
    trace = ControlTrace()
    trace.begin_tick(1., 100., None)
    trace.target_attempt([1.], 1.001)
    trace.target_published(1.002)
    trace.begin_tick(2., 101., .02)
    trace.target_attempt([2.], 2.001)
    value = report(trace)
    assert value['target_attempt_count'] == 2
    assert value['target_publish_count'] == 1
    assert value['last_published_target'] == [1.]
    assert value['last_published_time'] == 1.002
    assert value['history'][-1]['target_attempt'] == {'pose': [2.], 'time': 2.001}
    assert value['history'][-1]['target_published'] is False
    assert value['history'][-1]['target_published_time'] is None


def test_latest_loop_snapshot_is_retained_if_failure_precedes_next_snapshot():
    trace = ControlTrace(max_ticks=1)
    trace.begin_tick(1., 100., None)
    trace.update(robot_snapshot={'age': .01, 'pose': np.zeros(7)})
    trace.begin_tick(2., 101., 1.)
    value = report(trace)
    assert 'robot_snapshot' not in value['history'][0]
    assert value['latest_loop_snapshot']['age'] == .01
    assert value['latest_loop_snapshot_time'] == 1.
    assert value['robot_snapshot'] is None  # Never pretend an old loop sample caused the fault.


def test_report_is_strict_json_even_with_numpy_and_nonfinite_diagnostics():
    trace = ControlTrace()
    trace.begin_tick(np.float64(1.), float('inf'), None)
    trace.update(robot_snapshot={'age': np.float64('inf'), 'dq': np.array([0., np.nan, -np.inf]),
                                 'errors': [], 'count': np.int64(3), 'valid': np.bool_(True)},
                 metrics=(float('nan'), np.float32('inf'), np.longdouble('nan')))
    value = report(trace)
    assert value['history'][0]['wall_time'] is None
    assert value['latest_loop_snapshot']['dq'] == [0., None, None]
    assert value['latest_loop_snapshot']['age'] is None
    assert value['latest_loop_snapshot']['count'] == 3
    assert value['latest_loop_snapshot']['valid'] is True
    assert value['history'][0]['metrics'] == [None, None, None]
    json.dumps(value, allow_nan=False)


def test_publication_record_requires_current_attempt_and_is_not_double_counted():
    trace = ControlTrace()
    with pytest.raises(RuntimeError, match='begin_tick'):
        trace.update(phase='approach')
    with pytest.raises(RuntimeError, match='begin_tick'):
        trace.target_attempt([1.], 1.)
    trace.begin_tick(1., 100., None)
    with pytest.raises(RuntimeError, match='No attempted target'):
        trace.target_published(1.001)
    trace.target_attempt([1.], 1.002)
    trace.target_published(1.003)
    with pytest.raises(RuntimeError, match='No attempted target'):
        trace.target_published(1.004)
    trace.target_attempt([2.], 1.005)
    trace.begin_tick(2., 101., .02)
    with pytest.raises(RuntimeError, match='No attempted target'):
        trace.target_published(2.001)
    assert report(trace)['target_publish_count'] == 1


@pytest.mark.parametrize('size', [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(size):
    with pytest.raises(ValueError, match='positive integer'):
        ControlTrace(max_ticks=size)
