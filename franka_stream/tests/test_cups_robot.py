from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.robot import Robot, GripperHandle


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


def test_cancel_before_goal_ack_is_latched_and_waits_for_result():
    r = bare_robot()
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


def test_result_distinguishes_device_failure_error_rejection_and_success():
    r = bare_robot()
    for ros_status, success, error, expected in [(4,True,"","succeeded"),(6,False,"","failed"),
                                                (6,False,"connection lost","failed")]:
        goal = Goal()
        goal.result = Future(NS(status=ros_status,result=NS(success=success,error=error)), True)
        result = r.gripper_poll(GripperHandle("grasp", 100., Future(goal, True)))
        assert result["status"] == expected and result["error"] == error
        assert result["ros_status"] == ros_status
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
        assert init_options == ([{"signal_handler_options":no_signals}] if owns_context else [])
        with pytest.raises(RuntimeError, match="Preview"): robot.send_pose(np.zeros(7))
        with pytest.raises(RuntimeError, match="Preview"): robot.gripper_start("grasp", .03)
    finally:
        robot.close()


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
    assert calls == ["cancel"] + (["stop"] if cancel_fails else []) + ["executor_shutdown","join","node_destroy","context_shutdown"]
