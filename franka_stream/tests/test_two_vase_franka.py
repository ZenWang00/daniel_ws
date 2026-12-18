import copy
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

import two_vase_franka as adapter
from two_vase_franka import DirectInput, left_stick, create_control, check_feedback, paced_step, TulipControl


class Device:
    def __init__(self, values):
        self.values=iter(values)
    def read(self):
        return next(self.values)


class DirectXboxTests(unittest.TestCase):
    def test_stick_operates_without_lb_and_lb_release_does_not_reset_it(self):
        inputs=DirectInput()
        pad=Device([((0,0,0),False,True),((.5,0,0),False,False),
                    ((.5,0,0),True,False),((.5,0,0),False,True),((0,0,0),False,False)])
        self.assertFalse(inputs.read(pad).any())
        commands=[inputs.read(pad) for _ in range(3)]
        for value in commands:
            self.assertGreater(value[1],0)
            np.testing.assert_allclose(value,commands[0])
        self.assertFalse(inputs.read(pad).any())

    def test_initial_deflection_waits_for_center_once(self):
        inputs=DirectInput()
        pad=Device([((1,0,0),False,True),((0,0,0),False,False),((1,0,0),False,False)])
        self.assertFalse(inputs.read(pad).any())
        self.assertFalse(inputs.read(pad).any())
        self.assertTrue(inputs.read(pad).any())

    def test_axes_match_original_right_up_mapping(self):
        np.testing.assert_allclose(left_stick([0,-1,1]),[1,0])
        np.testing.assert_allclose(left_stick([1,0,-1]),[0,1])
        self.assertLessEqual(np.linalg.norm(left_stick([1,-1,0])),1.)
        with self.assertRaises(ValueError):
            left_stick([np.nan,0,0])

    def test_adapter_returns_original_controller_and_neutral_freezes_it(self):
        pose=np.array([.3,0,.2,0,0,0,1.])
        scene=dict(controller='ReKepLab/ReKep/tulip_control.py:TulipControl',
                   stem_bottom=[.3,0,.1],stem_top=[.3,0,.3],
                   mouths=[[.5,-.15,.08],[.5,.15,.08]],
                   bases=[[.5,-.15,.05],[.5,.15,.05]],camera_right_world=[1,0,0])
        ctl=create_control(scene,pose,[0,-.7,0],[.85,.7,.9],.02)
        self.assertIs(type(ctl),TulipControl)
        before=ctl.pose.copy()
        np.testing.assert_array_equal(ctl.step([0,0],.02,scene['mouths'],scene['bases']),before)
        after=ctl.step([.5,0],.02,scene['mouths'],scene['bases'])
        self.assertGreater(np.linalg.norm(after-before),0.)
        np.testing.assert_array_equal(ctl.step([0,0],.02,scene['mouths'],scene['bases']),after)

    def test_stale_feedback_rejects_commands(self):
        pose=np.array([.3,0,.2,0,0,0,1.])
        check_feedback(pose,pose,0.,.02)
        for age,dt in [(.21,.02),(0.,.11)]:
            with self.assertRaises(ValueError):
                check_feedback(pose,pose,age,dt)


class FeedbackPacingTests(unittest.TestCase):
    def setUp(self):
        self.pose=np.array([.3,0,.2,0,0,0,1.])
        self.scene=dict(controller='ReKepLab/ReKep/tulip_control.py:TulipControl',
                        stem_bottom=[.3,0,.1],stem_top=[.3,0,.3],
                        mouths=[[.5,-.15,.08],[.5,.15,.08]],
                        bases=[[.5,-.15,.05],[.5,.15,.05]],camera_right_world=[1,0,0])
        self.control=create_control(self.scene,self.pose,[0,-.7,0],[.85,.7,.9],.005)

    def step(self, measured, stick=(1,0), mouths=None, bases=None):
        return paced_step(self.control,stick,.02,
                          self.scene['mouths'] if mouths is None else mouths,
                          self.scene['bases'] if bases is None else bases,measured)

    def assert_unchanged(self, before):
        for name in ('pose','u','evidence','beliefs','mouths','bases'):
            np.testing.assert_array_equal(getattr(self.control,name),getattr(before,name))
        self.assertEqual(self.control.active,before.active)
        self.assertEqual(self.control.blend_travel,before.blend_travel)

    def test_pose_lag_waits_before_the_existing_hard_exit(self):
        # Synthetic 18 mm / 0.075 rad lag: above the pacing thresholds but below
        # the existing 20 mm / 0.12 rad hard limits.
        measured=self.pose.copy()
        measured[0]-=.018
        measured[3:]=Rotation.from_rotvec([0,.075,0]).as_quat()
        before=copy.deepcopy(self.control)
        check_feedback(measured,self.control.pose,0.,.02)
        result,command,reason=self.step(measured)
        self.assertIs(result,self.control)
        self.assertTrue(reason)
        np.testing.assert_array_equal(command,before.pose)
        self.assert_unchanged(before)

    def test_angular_lag_alone_waits_without_advancing(self):
        measured=self.pose.copy()
        measured[3:]=Rotation.from_rotvec([.05,0,0]).as_quat()
        before=copy.deepcopy(self.control)
        check_feedback(measured,self.control.pose,0.,.02)
        result,command,reason=self.step(measured)
        self.assertIs(result,self.control)
        self.assertTrue(reason)
        np.testing.assert_array_equal(command,before.pose)
        self.assert_unchanged(before)

    def test_visual_candidate_rejected_without_committing_controller_state(self):
        # A newly measured rim can move the Cartesian target even at low cursor speed.
        mouths=np.asarray(self.scene['mouths'])+[0,0,.015]
        bases=np.asarray(self.scene['bases'])+[0,0,.015]
        before=copy.deepcopy(self.control)
        proposed=copy.deepcopy(self.control).step([1,0],.02,mouths,bases)
        self.assertGreater(np.linalg.norm(proposed[:3]-self.pose[:3]),.012)
        check_feedback(self.pose,proposed,0.,.02)
        result,command,reason=self.step(self.pose,mouths=mouths,bases=bases)
        self.assertIs(result,self.control)
        self.assertTrue(reason)
        np.testing.assert_array_equal(command,before.pose)
        self.assert_unchanged(before)

    def test_feedback_catching_up_resumes_original_controller_step(self):
        lagged=self.pose.copy()
        lagged[0]-=.007
        result,_,reason=self.step(lagged)
        self.assertIs(result,self.control)
        self.assertTrue(reason)
        expected=copy.deepcopy(self.control)
        expected_command=expected.step([1,0],.02,self.scene['mouths'],self.scene['bases'])
        result,command,reason=self.step(self.pose)
        self.assertIsNone(reason)
        np.testing.assert_allclose(command,expected_command)
        np.testing.assert_allclose(result.u,expected.u)
        np.testing.assert_allclose(result.evidence,expected.evidence)
        self.assertGreater(np.linalg.norm(result.u-self.control.u),0.)

    def test_centered_stick_does_not_advance_pose_cursor_or_beliefs(self):
        self.control=self.step(self.pose)[0]
        before=copy.deepcopy(self.control)
        result,command,reason=self.step(self.control.pose,stick=(0,0))
        self.assertIsNone(reason)
        for name in ('pose','u','evidence','beliefs'):
            np.testing.assert_array_equal(getattr(result,name),getattr(before,name))
        self.assertEqual(result.blend_travel,before.blend_travel)
        if command is not None:
            np.testing.assert_array_equal(command,before.pose)


class LiveRunIsolationTests(unittest.TestCase):
    def isolated_run(self, valid_at, axes_at=lambda elapsed:(.6,0,0), duration=3.5,
                     mutate_invalid_arrays=False, controller_state_at=lambda elapsed:'active',
                     expected_error=None,startup_cache=False,corrupt_cache=None):
        with tempfile.TemporaryDirectory() as folder:
            clock=SimpleNamespace(now=100.)
            def sleep(seconds):
                clock.now+=seconds
            wall_start=datetime(2000,1,1,12,0,tzinfo=timezone.utc).timestamp()
            fake_time=SimpleNamespace(monotonic=lambda:clock.now,sleep=sleep,
                                      time=lambda:wall_start+clock.now-100.)
            pose=np.array([.3,0,.2,0,0,0,1.])
            scene=dict(controller='ReKepLab/ReKep/tulip_control.py:TulipControl',
                       tcp_pose=pose.tolist(),stem_bottom=[.3,0,.1],stem_top=[.3,0,.3],
                       mouths=[[.5,-.15,.08],[.5,.15,.08]],
                       bases=[[.5,-.15,.05],[.5,.15,.05]],camera_right_world=[1,0,0],
                       insertion_target={'mode':'isolated_test'})
            if startup_cache:
                evidence=Path(folder)/'cup-observation.json'
                evidence.write_text(json.dumps(dict(mouths=scene['mouths'],bases=scene['bases'])))
                scene['startup_visual_cache']=dict(
                    mouths=copy.deepcopy(scene['mouths']),bases=copy.deepcopy(scene['bases']),
                    observed_utc=datetime.fromtimestamp(wall_start-12.,timezone.utc).isoformat(),
                    provenance_file=str(evidence),provenance_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
                if corrupt_cache is not None:
                    corrupt_cache(scene['startup_visual_cache'])
            sent=[]
            calls=[]
            robot_created=[]
            original_paced_step=adapter.paced_step

            def capture_step(control,stick,dt,mouths,bases,measured):
                calls.append(dict(time_s=clock.now-100.,stick=np.asarray(stick).copy(),
                                  mouths=np.asarray(mouths).copy(),bases=np.asarray(bases).copy()))
                return original_paced_step(control,stick,dt,mouths,bases,measured)

            class FakePad:
                name='isolated test Xbox'
                def __init__(self,device):
                    self.reads=0
                def __enter__(self):
                    return self
                def __exit__(self,*args):
                    pass
                def read(self):
                    self.reads+=1
                    # Center once; all subsequent input is from the current tick.
                    axes=(0,0,0) if self.reads==1 else axes_at(clock.now-100.)
                    return axes,False,self.reads==1

            class FakeFranka:
                def __init__(self):
                    robot_created.append(True)
                    self.pose=pose.copy()
                    self.node=object()
                def pose_with_age(self):
                    return self.pose[:3].copy(),self.pose[3:].copy(),0.
                def stream(self,xyz,quat):
                    sent.append((clock.now-100.,np.r_[xyz,quat]))
                    self.pose=np.r_[xyz,quat]
                def shutdown(self):
                    pass

            class FakeControllerStatus:
                def __init__(self,node):
                    pass
                def __enter__(self):
                    self.check()
                    return self
                def __exit__(self,*args):
                    pass
                def check(self):
                    state=controller_state_at(clock.now-100.)
                    if state!='active':
                        raise RuntimeError(f'Controller cartesian_stream_controller is {state}; target output stopped')
                    return dict(state=state,age_s=0.)

            class FakeMonitor:
                def __init__(self,loaded_scene):
                    self.mouths=np.asarray(loaded_scene['mouths'])
                    self.bases=np.asarray(loaded_scene['bases'])
                def __enter__(self):
                    return self
                def __exit__(self,*args):
                    pass
                def observe(self,measured):
                    valid=valid_at(clock.now-100.)
                    if valid:
                        self.mouths[:]=scene['mouths']
                        self.bases[:]=scene['bases']
                    elif mutate_invalid_arrays:
                        # A realistic reused observation buffer must not corrupt
                        # the independently cached last valid geometry.
                        self.mouths[:]=9.
                        self.bases[:]=8.
                    return dict(valid=valid,status='tracking' if valid else 'isolated occlusion',
                                mouths=self.mouths,bases=self.bases)

            # Stub every module imported inside run: no ROS, camera or robot IO.
            robot_module=ModuleType('franka_client')
            robot_module.Franka=FakeFranka
            workspace_module=ModuleType('xbox_teleop')
            workspace_module.live_workspace=lambda robot:(np.array([0,-.7,0]),np.array([.85,.7,.9]))
            monitor_module=ModuleType('pencil_mugs_monitor')
            monitor_module.SceneMonitor=FakeMonitor
            status_module=ModuleType('controller_status')
            status_module.ControllerStatus=FakeControllerStatus
            scene_file=Path(folder)/'scene.json'
            scene_file.write_text(json.dumps(scene))
            args=SimpleNamespace(output=Path(folder)/'run',scene=scene_file,live=True,
                                 device='isolated-test-device',duration=duration,speed=.005)
            console=io.StringIO()
            with patch.dict(sys.modules,{'franka_client':robot_module,'xbox_teleop':workspace_module,
                                         'pencil_mugs_monitor':monitor_module,'controller_status':status_module}), \
                    patch.object(adapter,'XboxPad',FakePad),patch.object(adapter,'time',fake_time), \
                    patch.object(adapter,'paced_step',side_effect=capture_step), \
                    redirect_stdout(console):
                result=adapter.run(args)
            summary=json.loads((args.output/'summary.json').read_text())
            rows=[json.loads(line) for line in (args.output/'trajectory.jsonl').read_text().splitlines()]
            if expected_error is None:
                self.assertEqual(result,0)
                self.assertTrue(summary['complete'])
                self.assertNotIn('error',summary)
                self.assertGreaterEqual(clock.now-100.,duration)
            else:
                self.assertEqual(result,2)
                self.assertFalse(summary['complete'])
                self.assertIn(expected_error,summary['error'])
            self.assertEqual(summary['commands_sent'],len(sent))
            return SimpleNamespace(summary=summary,rows=rows,sent=sent,calls=calls,scene=scene,
                                   console=console.getvalue(),robot_created=robot_created)

    def test_startup_occlusion_uses_verified_cache_and_current_input_only(self):
        def axes(elapsed):
            if elapsed<.3 or elapsed>=.9:
                return (0,0,0)
            return (0,-.6,0) if elapsed<.6 else (0,.6,0)
        result=self.isolated_run(lambda elapsed:False,axes_at=axes,duration=1.1,
                                 startup_cache=True,mutate_invalid_arrays=True)
        self.assertTrue(result.sent)
        self.assertTrue(all(row['visual_target_source']=='cached' for row in result.rows))
        self.assertTrue(all(abs(row['visual_cache_age_s']-(12.+row['time_s']))<1e-8
                            for row in result.rows))
        self.assertTrue(all('command' not in row for row in result.rows
                            if row['time_s']<.3 or row['time_s']>=.9))
        self.assertTrue(all(.3<=t<.9 for t,_ in result.sent))
        self.assertTrue(all(.3<=call['time_s']<.9 for call in result.calls))
        for call in result.calls:
            np.testing.assert_array_equal(call['mouths'],result.scene['mouths'])
            np.testing.assert_array_equal(call['bases'],result.scene['bases'])
            if call['time_s']<.6:
                self.assertGreater(call['stick'][0],0)
            else:
                self.assertLess(call['stick'][0],0)
        forward=[r for r in result.rows if 'command' in r and r['time_s']<.6]
        reverse=[r for r in result.rows if 'command' in r and r['time_s']>=.6]
        self.assertGreater(forward[-1]['u'][0],forward[0]['u'][0])
        self.assertLess(reverse[-1]['u'][0],forward[-1]['u'][0])
        source=result.summary['startup_visual_cache']
        self.assertEqual(source['provenance_file'],result.scene['startup_visual_cache']['provenance_file'])
        self.assertEqual(source['provenance_sha256'],result.scene['startup_visual_cache']['provenance_sha256'])
        self.assertAlmostEqual(source['age_at_initialization_s'],12.)

    def test_current_observation_replaces_startup_cache_and_resets_age(self):
        result=self.isolated_run(lambda elapsed:elapsed>=.3,duration=.5,startup_cache=True)
        self.assertTrue(all(row['visual_target_source']=='cached' and row['visual_cache_age_s']>=12.
                            for row in result.rows if row['time_s']<.3))
        current=[row for row in result.rows if row['time_s']>=.3]
        self.assertTrue(current)
        self.assertTrue(all(row['visual_target_source']=='current' and row['visual_cache_age_s']==0.
                            for row in current))

    def test_corrupt_startup_cache_rejected_before_robot_creation(self):
        cases={
            'hash_mismatch':dict(provenance_sha256='0'*64),
            'wrong_shape':dict(mouths=[[0,0,.08]]),
            'non_finite':dict(bases=[[0,0,float('nan')],[0,0,.05]]),
            'base_above_rim':dict(bases=[[.5,-.15,.09],[.5,.15,.05]]),
            'future_observation':dict(observed_utc='2000-01-01T12:00:01+00:00'),
            'missing_timezone':dict(observed_utc='2000-01-01T11:59:48'),
            'relative_provenance':dict(provenance_file='cup-observation.json'),
        }
        for name,changes in cases.items():
            with self.subTest(name=name):
                result=self.isolated_run(lambda elapsed:False,startup_cache=True,
                                         corrupt_cache=lambda cache:cache.update(changes),
                                         expected_error='Invalid startup_visual_cache')
                self.assertFalse(result.robot_created)
                self.assertFalse(result.sent)
                self.assertNotIn('LIVE_READY',result.console)

    def test_inactive_controller_at_startup_never_reports_ready(self):
        result=self.isolated_run(lambda elapsed:True,controller_state_at=lambda elapsed:'inactive',
                                 expected_error='cartesian_stream_controller is inactive')
        self.assertFalse(result.sent)
        self.assertNotIn('LIVE_READY',result.console)

    def test_inactive_controller_stops_output_even_with_fresh_pose_feedback(self):
        result=self.isolated_run(lambda elapsed:True,
                                 controller_state_at=lambda elapsed:'active' if elapsed<.75 else 'inactive',
                                 expected_error='cartesian_stream_controller is inactive')
        self.assertTrue(result.sent)
        self.assertTrue(all(t<.75 for t,_ in result.sent))
        self.assertTrue(all(row['controller_state']=='active' for row in result.rows))

    def test_without_any_valid_observation_waits_then_recovers_without_restart(self):
        for recovery_at in (None,3.):
            with self.subTest(recovery_at=recovery_at):
                result=self.isolated_run(lambda elapsed:recovery_at is not None and elapsed>=recovery_at)
                rows=result.rows
                self.assertTrue(any(row['time_s']>2.5 and 'output_suppressed' in row for row in rows))
                unavailable=[row for row in rows if recovery_at is None or row['time_s']<recovery_at]
                self.assertTrue(all(row['visual_target_source']=='unavailable' for row in unavailable))
                self.assertTrue(all(row['visual_cache_age_s'] is None for row in unavailable))
                self.assertTrue(all('command' not in row for row in unavailable))
                if recovery_at is None:
                    self.assertEqual(result.summary['commands_sent'],0)
                    self.assertFalse(result.calls)
                else:
                    self.assertGreater(result.summary['commands_sent'],0)
                    self.assertTrue(all(t>=recovery_at for t,_ in result.sent))

    def test_long_occlusion_uses_cached_geometry_and_current_stick_until_recovery(self):
        def current_axes(elapsed):
            if elapsed<1.:
                return (.6,0,0)       # Original direction before occlusion.
            if elapsed<2.6:
                return (0,0,0)        # Neutral must stop progression during loss.
            if elapsed<3.4:
                return (0,-.6,0)      # Resume in a new direction, without LB.
            return (0,.6,0)           # Then reverse while vision is still lost.

        result=self.isolated_run(lambda elapsed:elapsed<.2 or elapsed>=4.2,
                                 axes_at=current_axes,duration=4.5,mutate_invalid_arrays=True)
        rows=result.rows
        cached=[row for row in rows if .2<=row['time_s']<4.2]
        self.assertTrue(all(row['vision']=='isolated occlusion' for row in cached))
        self.assertTrue(all(row['visual_target_source']=='cached' for row in cached))
        self.assertTrue(any(row['visual_cache_age_s']>2. and 'command' in row for row in cached))
        self.assertTrue(all('output_suppressed' not in row for row in cached))
        neutral=[row for row in cached if 1.<=row['time_s']<2.6]
        self.assertTrue(neutral)
        self.assertTrue(all(not any(row['stick']) and 'command' not in row for row in neutral))
        self.assertFalse(any(1.<=call['time_s']<2.6 for call in result.calls))
        # Mutating the monitor's reused arrays during loss did not alter the cache.
        for call in result.calls:
            np.testing.assert_array_equal(call['mouths'],result.scene['mouths'])
            np.testing.assert_array_equal(call['bases'],result.scene['bases'])
        commands=[row for row in rows if 'command' in row]
        before_neutral=[row for row in commands if row['time_s']<1.][-1]
        resumed=next(row for row in commands if row['time_s']>=2.6)
        self.assertGreater(resumed['u'][0],before_neutral['u'][0])
        self.assertAlmostEqual(resumed['u'][1],before_neutral['u'][1])
        before_reverse=[row for row in commands if row['time_s']<3.4][-1]
        reversed_row=next(row for row in commands if row['time_s']>=3.4)
        self.assertLess(reversed_row['u'][0],before_reverse['u'][0])
        self.assertAlmostEqual(reversed_row['u'][1],before_reverse['u'][1])
        recovered=[row for row in rows if row['time_s']>=4.2]
        self.assertTrue(recovered)
        self.assertTrue(all(row['visual_target_source']=='current' and row['visual_cache_age_s']==0.
                            for row in recovered))


if __name__=='__main__':
    unittest.main()
