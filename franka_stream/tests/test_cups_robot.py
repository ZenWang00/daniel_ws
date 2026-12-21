from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.robot import Robot, GripperHandle, RobotStateError, ControllerStatusError, check_robot_state


class Future:
    def __init__(self, value=None, done=False):
        self.value, self.finished = value, done
    def done(self): return self.finished
    def result(self): return self.value


class Goal:
    accepted = True
    def __init__(self):
        self.result = Future()
        self.cancels = 0
    def get_result_async(self): return self.result
    def cancel_goal_async(self):
        self.cancels += 1
        return Future(NS(return_code=0), True)


class CachedStatus:
    def __init__(self, error=None):
        self.error, self.checks = error, 0
    def check(self):
        self.checks += 1
        if self.error:
            raise RuntimeError(self.error)
        return {'state': 'active', 'age_s': .01}
    def close(self): pass


def bare_robot():
    r = Robot.__new__(Robot)
    r.live = True
    r.clock = lambda: 100.
    r._width, r._width_at = .03, 99.9
    r._lock = threading.Lock()
    r._state = None
    r._state_error = None
    r._stop_future = None
    r._stop_client = NS(service_is_ready=lambda: True,
                        call_async=lambda request: Future(NS(success=True), True))
    r._trigger_type = NS(Request=lambda: None)
    r._controller_status = CachedStatus()
    return r


def stamped(position=(.4,0,.3), frame="fr3_link0"):
    return NS(header=NS(frame_id=frame), pose=NS(
        position=NS(x=position[0], y=position[1], z=position[2]),
        orientation=NS(x=0.,y=0.,z=0.,w=1.)))


def state_message():
    return NS(o_t_ee=stamped(), f_t_ee=stamped((0,0,.1034)),
              measured_joint_state=NS(name=[f"fr3_joint{i}" for i in range(7,0,-1)],
                                      position=[.7,.6,.5,.4,.3,.2,.1]),
              current_errors=NS(get_fields_and_field_types=lambda: {}), robot_mode=2)


def test_full_state_keeps_q_pose_and_actual_tool_transform_in_one_sample():
    r = bare_robot()
    r._on_state(state_message())
    state = r.snapshot()
    np.testing.assert_allclose(state["q"], [.1,.2,.3,.4,.5,.6,.7])
    np.testing.assert_allclose(state["F_T_EE"][:3,3], [0,0,.1034])
    assert state["age"] == 0. and state["width_age"] == pytest.approx(.1)
    for field in ('dq', 'dq_d', 'last_motion_errors', 'control_command_success_rate',
                  'source_stamp', 'robot_time'):
        assert state[field] is None
    state["q"][0] = 9.
    assert r.snapshot()["q"][0] == .1
    bad = state_message(); bad.o_t_ee.header.frame_id = "map"
    r._on_state(bad)
    with pytest.raises(RuntimeError, match="base frame"): r.snapshot()


@pytest.mark.parametrize('changed', [
    {'age': .201}, {'errors': ['communication_constraints_violation']}, {'robot_mode': 4},
])
def test_direct_cup_input_cannot_publish_through_robot_state_faults(changed):
    r = bare_robot()
    state = dict(age=0., errors=[], robot_mode=2, pose=np.array([.4, 0., .3, 0., 0., 0., 1.]))
    state.update(changed)
    r.snapshot = lambda: state
    published = []
    r._publisher = NS(publish=published.append)
    with pytest.raises(RuntimeError, match='Robot state is stale or the controller is not ready'):
        r.send_pose(state['pose'])
    assert published == []
    assert r._controller_status.checks == 0


@pytest.mark.parametrize('mode', [1, 2])
@pytest.mark.parametrize('error', [
    'Controller cartesian_stream_controller is inactive; target output stopped',
    'Controller status unavailable for cartesian_stream_controller',
    'Controller status expired for cartesian_stream_controller: last query 1.01 s ago',
])
def test_controller_failure_rejects_pose_and_new_gripper_commands_with_healthy_robot(mode, error):
    r = bare_robot()
    msg = state_message(); msg.robot_mode = mode
    r._on_state(msg)
    state = r.snapshot()
    r.snapshot = lambda: state
    r._active = None
    published, goals = [], []
    r._publisher = NS(publish=published.append)
    r._clients = {kind: NS(server_is_ready=lambda: True, send_goal_async=goals.append)
                  for kind in ('open', 'grasp')}
    r._controller_status.error = error
    operations = [lambda: r.send_pose(state['pose']),
                  lambda: r.gripper_start('open', .08),
                  lambda: r.gripper_start('grasp', .03)]
    for operation in operations:
        with pytest.raises(ControllerStatusError) as caught:
            operation()
        assert str(caught.value) == error
        assert caught.value.controller_error == error
        assert not hasattr(caught.value, 'reasons')
        assert caught.value.robot_snapshot['robot_mode'] == mode
        assert caught.value.robot_snapshot['errors'] == []
    state['pose'][0] = 99.
    assert caught.value.robot_snapshot['pose'][0] == .4
    assert not published and not goals


def test_controller_check_does_not_invent_an_exact_robot_sample_or_query_service():
    r = bare_robot()
    r.snapshot = lambda: pytest.fail('Controller check re-read a different robot sample')
    assert r.check_controller() == {'state': 'active', 'age_s': .01}
    r._controller_status.error = 'Controller status unavailable'
    with pytest.raises(ControllerStatusError) as caught:
        r.check_controller()
    assert caught.value.robot_snapshot is None
    r._controller_status = None
    with pytest.raises(ControllerStatusError, match='unavailable'):
        r.check_controller()


def test_active_controller_preserves_pose_publication():
    r = bare_robot()
    r._on_state(state_message())
    published = []
    r._publisher = NS(publish=published.append)
    r._pose_type = stamped
    r.node = NS(get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: 'stamp')))
    pose = r.snapshot()['pose']; pose[0] += .01
    r.send_pose(pose)
    assert len(published) == 1
    assert published[0].pose.position.x == pytest.approx(.41)
    assert r._controller_status.checks == 1


def test_guard_reports_all_reasons_and_retains_the_rejected_sample():
    r = bare_robot()
    state = dict(age=.251, robot_mode=4, errors=['communication_constraints_violation'],
                 pose=np.array([.4, 0., .3, 0., 0., 0., 1.]), q=np.arange(7.),
                 last_motion_errors=['joint_velocity_violation'],
                 source_stamp={'sec': 5, 'nanosec': 12})
    r.snapshot = lambda: state
    published = []
    r._publisher = NS(publish=published.append)
    with pytest.raises(RobotStateError) as caught:
        r.send_pose(state['pose'])
    error = caught.value
    assert error.reasons == ('state_stale', 'robot_errors', 'mode_not_ready')
    assert 'state_age_s=0.251' in str(error)
    assert 'robot_mode=4' in str(error)
    assert 'communication_constraints_violation' in str(error)
    assert published == []
    state['errors'].clear()
    state['last_motion_errors'].clear()
    state['pose'][0] = 9.
    state['q'][0] = 99.
    state['source_stamp']['sec'] = 100
    assert error.robot_snapshot['errors'] == ['communication_constraints_violation']
    assert error.robot_snapshot['last_motion_errors'] == ['joint_velocity_violation']
    assert error.robot_snapshot['pose'][0] == .4
    assert error.robot_snapshot['q'][0] == 0.
    assert error.robot_snapshot['source_stamp'] == {'sec': 5, 'nanosec': 12}


@pytest.mark.parametrize('mode', [1, 2])
def test_motion_guard_keeps_existing_age_boundary_and_allowed_modes(mode):
    # Diagnostic history and success rate do not silently introduce new gates.
    state = dict(age=.2, robot_mode=mode, errors=[],
                 last_motion_errors=['communication_constraints_violation'],
                 control_command_success_rate=0.)
    check_robot_state(state)
    state['age'] = .200001
    with pytest.raises(RobotStateError) as caught:
        check_robot_state(state)
    assert caught.value.reasons == ('state_stale',)


def test_optional_message_diagnostics_preserve_order_source_time_and_history():
    r = bare_robot()
    msg = state_message()
    msg.header = NS(stamp=NS(sec=1797787236, nanosec=123456789))
    msg.time = 12.345
    msg.control_command_success_rate = .987
    msg.last_motion_errors = NS(communication_constraints_violation=True,
                               joint_velocity_violation=False,
                               get_fields_and_field_types=lambda: {
                                   'communication_constraints_violation': 'boolean',
                                   'joint_velocity_violation': 'boolean'})
    msg.measured_joint_state.velocity = np.arange(7., 0., -1.)
    msg.desired_joint_state = NS(name=[f'fr3_joint{i}' for i in range(1, 8)],
                                 velocity=np.arange(11., 18.))
    r._on_state(msg)
    state = r.snapshot()
    np.testing.assert_array_equal(state['dq'], np.arange(1., 8.))
    np.testing.assert_array_equal(state['dq_d'], np.arange(11., 18.))
    assert state['source_stamp'] == {'sec': 1797787236, 'nanosec': 123456789}
    assert state['robot_time'] == 12.345
    assert state['control_command_success_rate'] == .987
    assert state['last_motion_errors'] == ['communication_constraints_violation']
    check_robot_state(state)  # A historical error does not reject a healthy sample.
    msg.measured_joint_state.velocity[:] = 99.
    state['dq'][:] = 88.
    state['dq_d'][:] = 77.
    state['source_stamp']['sec'] = -1
    state['last_motion_errors'].clear()
    state['errors'].append('not_a_real_error')
    fresh = r.snapshot()
    np.testing.assert_array_equal(fresh['dq'], np.arange(1., 8.))
    np.testing.assert_array_equal(fresh['dq_d'], np.arange(11., 18.))
    assert fresh['source_stamp']['sec'] == 1797787236
    assert fresh['last_motion_errors'] == ['communication_constraints_violation']
    assert fresh['errors'] == []


def test_invalid_optional_diagnostics_do_not_discard_valid_robot_state():
    r = bare_robot()
    msg = state_message()
    msg.measured_joint_state.velocity = [0.]
    msg.desired_joint_state = NS(name=['other'], velocity=[1.])
    msg.time = float('nan')
    msg.control_command_success_rate = float('inf')
    msg.last_motion_errors = NS()
    msg.header = NS(stamp=NS(sec=float('nan'), nanosec=0))
    r._on_state(msg)
    state = r.snapshot()
    for field in ('dq', 'dq_d', 'robot_time', 'control_command_success_rate',
                  'last_motion_errors', 'source_stamp'):
        assert state[field] is None
    check_robot_state(state)


def test_cancel_before_goal_ack_is_latched_and_waits_for_result():
    r = bare_robot()
    r._controller_status.error = 'Controller cartesian_stream_controller is inactive'
    send = Future()
    h = GripperHandle("grasp", 100., send)
    r.gripper_cancel(h)
    assert h.cancel_requested and h.goal is None
    goal = Goal(); send.value, send.finished = goal, True
    assert r.gripper_poll(h)["status"] == "pending"
    assert goal.cancels == 1
    assert r.gripper_poll(h)["status"] == "pending"
    goal.result.value = NS(status=5, result=NS(success=False,error="")); goal.result.finished = True
    assert r.gripper_poll(h)["status"] == "cancelled"
    assert goal.cancels == 1
    assert r._controller_status.checks == 0


def test_result_distinguishes_device_failure_error_rejection_and_success():
    r = bare_robot()
    for ros_status, success, error, expected in [(4,True,"","succeeded"),(6,False,"","failed"),
                                                (6,False,"connection lost","failed")]:
        goal = Goal()
        goal.result = Future(NS(status=ros_status,result=NS(success=success,error=error)), True)
        result = r.gripper_poll(GripperHandle("grasp", 100., Future(goal, True)))
        assert result["status"] == expected and result["error"] == error
        assert result["ros_status"] == ros_status
        assert result['action_success'] is success  # Raw evidence, not an empty-grasp decision.
    goal = Goal(); goal.accepted = False
    assert r.gripper_poll(GripperHandle("grasp", 100., Future(goal, True)))["status"] == "rejected"
    goal = Goal(); goal.result = Future(NS(status=0,result=NS(success=True,error="")), True)
    assert r.gripper_poll(GripperHandle("grasp", 100., Future(goal, True)))["status"] == "error"


def test_unconfirmed_cancel_timeout_does_not_free_the_action_slot():
    r = bare_robot()
    h = GripperHandle("grasp", 90., Future(), cancel_requested=True, cancel_at=94.)
    assert r.gripper_poll(h)["status"] == "timeout"
    assert h.terminal is None and r._stop_future is not None
    r._active = h
    r._clients = {"open": NS()}
    with pytest.raises(RuntimeError, match="has not terminated"):
        r.gripper_start("open", .08)


@pytest.mark.parametrize("owns_context", [False, True])
def test_preview_constructor_creates_only_subscriptions(monkeypatch, owns_context):
    calls = []
    class Node:
        def create_subscription(self, typ, topic, callback, qos):
            calls.append(("subscription", topic))
            if topic.endswith("/robot_state"): callback(state_message())
        def create_publisher(self, *args): raise AssertionError("Preview created a publisher")
        def create_client(self, *args): raise AssertionError("Preview created a service client")
        def destroy_node(self): pass
    class Executor:
        def add_node(self, node): pass
        def spin(self): pass
        def shutdown(self, timeout_sec): pass
    init_options = []
    no_signals = object()
    rclpy = ModuleType("rclpy"); rclpy.ok=lambda:not owns_context; rclpy.create_node=lambda name:Node()
    rclpy.init = lambda **kwargs:init_options.append(kwargs)
    rclpy.try_shutdown = lambda:None
    modules = {"rclpy":rclpy, "rclpy.executors":NS(SingleThreadedExecutor=Executor),
               "rclpy.qos":NS(qos_profile_sensor_data=object()),
               "rclpy.signals":NS(SignalHandlerOptions=NS(NO=no_signals)),
               "franka_msgs":ModuleType("franka_msgs"), "franka_msgs.msg":NS(FrankaRobotState=object),
               "sensor_msgs":ModuleType("sensor_msgs"), "sensor_msgs.msg":NS(JointState=object)}
    for name, module in modules.items(): monkeypatch.setitem(sys.modules,name,module)
    robot = Robot(live=False)
    try:
        assert len(calls) == 2
        assert robot._controller_status is None
        assert robot.check_controller() is None
        assert init_options == ([{"signal_handler_options":no_signals}] if owns_context else [])
        with pytest.raises(RuntimeError, match="Preview"): robot.send_pose(np.zeros(7))
        with pytest.raises(RuntimeError, match="Preview"): robot.gripper_start("grasp", .03)
    finally:
        robot.close()


@pytest.mark.parametrize('controller_state', ['active', 'inactive', 'unavailable'])
def test_live_constructor_confirms_controller_and_cleans_failed_startup(monkeypatch, controller_state):
    from concurrent.futures import Future as DoneFuture
    from controller_status import ControllerStatus

    calls, requests = [], []
    spin_started = threading.Event()
    state_received = []

    class Node:
        def create_subscription(self, typ, topic, callback, qos):
            if topic.endswith('/robot_state'):
                callback(state_message())
                state_received.append(True)
        def create_publisher(self, *args):
            return NS(publish=lambda msg: pytest.fail('Constructor published a target'))
        def create_client(self, typ, name):
            calls.append(('client', name))
            if name == '/franka_gripper/stop':
                return NS(service_is_ready=lambda: False)
            assert name == '/controller_manager/list_controllers'
            def query(request):
                requests.append(request)
                future = DoneFuture()
                future.set_result(NS(controller=[NS(name='cartesian_stream_controller',
                                                     state=controller_state)]))
                return future
            return NS(service_is_ready=lambda: controller_state != 'unavailable', call_async=query)
        def create_timer(self, period, callback):
            assert state_received and spin_started.wait(.5)
            calls.append('timer_created')
            return NS(cancel=lambda: calls.append('timer_cancelled'))
        def destroy_timer(self, timer): calls.append('timer_destroyed')
        def destroy_client(self, client): calls.append('watcher_client_destroyed')
        def destroy_node(self): calls.append('node_destroyed')

    class Executor:
        def add_node(self, node): pass
        def spin(self): spin_started.set()
        def shutdown(self, timeout_sec): calls.append('executor_shutdown')

    rclpy = ModuleType('rclpy')
    rclpy.ok = lambda: False
    rclpy.init = lambda **kwargs: None
    rclpy.create_node = lambda name: Node()
    rclpy.try_shutdown = lambda: calls.append('context_shutdown')
    modules = {
        'rclpy': rclpy, 'rclpy.executors': NS(SingleThreadedExecutor=Executor),
        'rclpy.qos': NS(qos_profile_sensor_data=object()),
        'rclpy.signals': NS(SignalHandlerOptions=NS(NO=object())),
        'rclpy.action': NS(ActionClient=lambda *args: NS()),
        'franka_msgs': ModuleType('franka_msgs'), 'franka_msgs.msg': NS(FrankaRobotState=object),
        'franka_msgs.action': NS(Grasp=object, Move=object),
        'sensor_msgs': ModuleType('sensor_msgs'), 'sensor_msgs.msg': NS(JointState=object),
        'geometry_msgs': ModuleType('geometry_msgs'), 'geometry_msgs.msg': NS(PoseStamped=object),
        'std_srvs': ModuleType('std_srvs'), 'std_srvs.srv': NS(Trigger=object),
        'controller_manager_msgs': ModuleType('controller_manager_msgs'),
        'controller_manager_msgs.srv': NS(ListControllers=NS(Request=lambda: object())),
        'controller_status': NS(ControllerStatus=lambda node: ControllerStatus(node, startup_timeout=.02)),
    }
    for name, module in modules.items(): monkeypatch.setitem(sys.modules, name, module)
    if controller_state == 'active':
        robot = Robot(live=True)
        try:
            assert robot.check_controller()['state'] == 'active'
            assert len(requests) == 1
        finally:
            robot.close()
        assert calls.index('executor_shutdown') < calls.index('timer_cancelled')
    else:
        with pytest.raises(ControllerStatusError, match=controller_state) as caught:
            Robot(live=True)
        assert caught.value.robot_snapshot is None
    assert calls.count('timer_destroyed') == 1
    assert calls.count('watcher_client_destroyed') == 1
    assert calls.count('executor_shutdown') == 1
    assert calls[-2:] == ['node_destroyed', 'context_shutdown']


def test_read_only_interface_check_requires_fresh_width_and_advertised_endpoints(monkeypatch):
    r = bare_robot()
    r._on_state(state_message())
    r.node = NS(count_subscribers=lambda topic: 1)
    actions = [('/franka_gripper/grasp', ['franka_msgs/action/Grasp']),
               ('/franka_gripper/move', ['franka_msgs/action/Move'])]
    monkeypatch.setitem(sys.modules, 'rclpy.action.graph', NS(get_action_names_and_types=lambda node: actions))
    assert r.interfaces()['ready']
    r._width_at = 90.
    assert not r.interfaces()['ready']
    r._width_at = 99.9
    actions.pop()
    assert r.interfaces()['missing_gripper_actions'] == ['/franka_gripper/move']
    assert not r.interfaces()['ready']


def test_thin_object_width_does_not_accept_fully_closed_empty_gripper():
    r = bare_robot()
    r._on_state(state_message())
    r._active = None
    sent = []
    def send_goal(goal): sent.append(goal); return Future()
    r._clients = {"grasp":NS(server_is_ready=lambda:True,send_goal_async=send_goal)}
    r._grasp_type = NS(Goal=lambda **kw:NS(epsilon=NS(),**kw))
    handle = r.gripper_start("grasp", .002)
    assert sent[0].epsilon.inner == .001
    assert sent[0].width - sent[0].epsilon.inner > 0
    assert sent[0].width + sent[0].epsilon.outer == pytest.approx(.08)
    assert handle is r._active
    with pytest.raises(RuntimeError,match="has not terminated"): r.gripper_start("grasp", .002)


@pytest.mark.parametrize("cancel_fails", [False, True])
def test_close_cancels_with_ros_alive_and_cleans_up_even_on_transport_error(cancel_fails):
    robot = bare_robot()
    calls = []
    robot._active = GripperHandle("grasp",100.,Future())
    robot._owns_context = True
    robot._rclpy = NS(try_shutdown=lambda:calls.append("context_shutdown"))
    robot._executor = NS(shutdown=lambda **kwargs:calls.append("executor_shutdown"))
    robot._thread = NS(join=lambda **kwargs:calls.append("join"))
    robot._controller_status.close = lambda:calls.append('watcher_close')
    robot.node = NS(destroy_node=lambda:calls.append("node_destroy"))
    robot._request_stop = lambda:calls.append("stop")
    def cancel(handle):
        calls.append("cancel")
        assert "context_shutdown" not in calls
        if cancel_fails:
            raise RuntimeError("transport failed")
        handle.terminal = {"status":"cancelled"}
    robot.gripper_cancel = cancel
    if cancel_fails:
        with pytest.raises(RuntimeError,match="transport failed"): robot.close()
    else:
        robot.close()
    assert calls == ["cancel"] + (["stop"] if cancel_fails else []) + ["executor_shutdown","join","watcher_close","node_destroy","context_shutdown"]
