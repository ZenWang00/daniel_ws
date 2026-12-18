"""Service/executor doubles only: no ROS installation or robot connection."""
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import controller_status
from controller_status import ControllerStatus


def response(state='active', name='cartesian_stream_controller'):
    return SimpleNamespace(controller=[SimpleNamespace(name=name,state=state)])


class Client:
    def __init__(self):
        self.ready=True
        self.defer=False
        self.response=response()
        self.requests=[]

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        future=Future()
        self.requests.append(future)
        if not self.defer:
            future.set_result(self.response)
        return future


class Node:
    def __init__(self):
        self.client=Client()
        self.timer=None
        self.destroyed_timers=[]
        self.destroyed_clients=[]

    def create_client(self, service_type, name):
        self.service_name=name
        return self.client

    def create_timer(self, period, callback):
        self.timer=SimpleNamespace(period=period,callback=callback,cancelled=False)
        def cancel():
            self.timer.cancelled=True
        self.timer.cancel=cancel
        return self.timer

    def destroy_timer(self, timer):
        self.destroyed_timers.append(timer)

    def destroy_client(self, client):
        self.destroyed_clients.append(client)


class ControllerStatusTests(unittest.TestCase):
    def setUp(self):
        self.clock=SimpleNamespace(now=100.)
        def sleep(seconds):
            self.clock.now+=seconds
        fake_time=SimpleNamespace(monotonic=lambda:self.clock.now,sleep=sleep)
        parent=ModuleType('controller_manager_msgs')
        service=ModuleType('controller_manager_msgs.srv')
        service.ListControllers=SimpleNamespace(Request=type('Request',(),{}))
        parent.srv=service
        modules=patch.dict(sys.modules,{'controller_manager_msgs':parent,
                                       'controller_manager_msgs.srv':service})
        modules.start()
        self.addCleanup(modules.stop)
        clock_patch=patch.object(controller_status,'time',fake_time)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        self.node=Node()

    def watcher(self, **kwargs):
        watcher=ControllerStatus(self.node,**kwargs)
        self.addCleanup(watcher.close)
        return watcher

    def test_startup_confirms_active_and_per_frame_checks_do_not_call_service(self):
        with self.watcher() as watcher:
            self.assertEqual(self.node.service_name,'/controller_manager/list_controllers')
            self.assertEqual(self.node.timer.period,.25)
            self.assertEqual(watcher.check(),dict(state='active',age_s=0.))
            for _ in range(100):
                watcher.check()
            self.assertEqual(len(self.node.client.requests),1)
            self.clock.now+=.25
            self.node.timer.callback()
            self.assertEqual(len(self.node.client.requests),2)
        self.assertTrue(self.node.timer.cancelled)
        self.assertEqual(len(self.node.destroyed_timers),1)
        self.assertEqual(len(self.node.destroyed_clients),1)

    def test_inactive_response_rejects_fresh_pose_independently(self):
        with self.watcher() as watcher:
            self.node.client.defer=True
            self.clock.now+=.25
            self.node.timer.callback()
            self.node.timer.callback()
            self.assertEqual(len(self.node.client.requests),2)  # One in flight.
            self.node.client.requests[-1].set_result(response('inactive'))
            with self.assertRaisesRegex(RuntimeError,'cartesian_stream_controller is inactive'):
                watcher.check()

    def test_missing_controller_rejects_startup_and_cleans_resources(self):
        self.node.client.response=response(name='joint_state_broadcaster')
        watcher=self.watcher()
        with self.assertRaisesRegex(RuntimeError,'missing'):
            watcher.__enter__()
        self.assertTrue(watcher.closed)
        self.assertTrue(self.node.timer.cancelled)
        self.assertEqual(len(self.node.destroyed_clients),1)

    def test_stale_cached_status_is_not_kept_alive_by_checking_it(self):
        with self.watcher() as watcher:
            self.clock.now+=1.01
            with self.assertRaisesRegex(RuntimeError,'status expired'):
                watcher.check()
            self.assertEqual(len(self.node.client.requests),1)

    def test_late_active_response_cannot_refresh_old_state(self):
        with self.watcher() as watcher:
            self.node.client.defer=True
            self.clock.now+=.25
            self.node.timer.callback()
            self.clock.now+=1.01
            self.node.client.requests[-1].set_result(response())
            with self.assertRaisesRegex(RuntimeError,'response expired'):
                watcher.check()

    def test_expired_inflight_query_stops_and_cleanup_cancels_future(self):
        watcher=self.watcher().__enter__()
        self.node.client.defer=True
        self.clock.now+=.25
        self.node.timer.callback()
        future=self.node.client.requests[-1]
        self.clock.now+=1.01
        self.node.timer.callback()
        with self.assertRaisesRegex(RuntimeError,'request expired'):
            watcher.check()
        watcher.close()
        watcher.close()
        self.assertTrue(future.cancelled())
        self.assertEqual(len(self.node.destroyed_timers),1)
        self.assertEqual(len(self.node.destroyed_clients),1)

    def test_missing_service_times_out_at_startup_without_blocking_calls(self):
        self.node.client.ready=False
        with self.assertRaisesRegex(RuntimeError,'status unavailable'):
            self.watcher(startup_timeout=.03).__enter__()
        self.assertFalse(self.node.client.requests)
        self.assertEqual(len(self.node.destroyed_clients),1)

    def test_failed_response_becomes_a_clear_control_loop_error(self):
        with self.watcher() as watcher:
            self.node.client.defer=True
            self.clock.now+=.25
            self.node.timer.callback()
            self.node.client.requests[-1].set_exception(RuntimeError('transport closed'))
            with self.assertRaisesRegex(RuntimeError,'query failed.*transport closed'):
                watcher.check()


if __name__=='__main__':
    unittest.main()
