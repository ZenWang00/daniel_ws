#!/usr/bin/env python3
"""Run the original Two-Vase-Tulip controller with local Xbox and Franka IO.

Use the physical Xbox directly, without an LB gate or replay-generated input.
Reuse TulipControl, including its finite, nonzero starting-axis validation.
"""
import argparse
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE/'ReKepLab/ReKep'))
from tulip_control import TulipControl
from xbox_input import XboxPad


def left_stick(raw):
    """Match CupGamepad's [right, up] and 0.10 deadzone using local joydev."""
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (3,) or not np.isfinite(raw).all() or np.any(np.abs(raw)>1):
        raise ValueError('Invalid local joystick axes')
    stick = np.array([-raw[1], raw[0]])
    stick = np.sign(stick)*np.maximum(np.abs(stick)-.10, 0.)/.90
    return stick/max(1., np.linalg.norm(stick))


class DirectInput:
    """Only initial centering is required. LB has no effect on this experiment."""
    def __init__(self):
        self.centered = False

    def read(self, device):
        axes, _lb, _legacy_reset = device.read()
        stick = left_stick(axes)
        if not self.centered:
            self.centered = not np.any(stick)
            return np.zeros(2)
        return stick


def create_control(scene, measured_pose, lower, upper, speed):
    if scene.get('controller') != 'ReKepLab/ReKep/tulip_control.py:TulipControl':
        raise ValueError('Scene must explicitly identify the original Two-Vase controller')
    return TulipControl(scene['stem_bottom'], scene['stem_top'], measured_pose,
                        scene['mouths'], scene['bases'], scene['camera_right_world'],
                        lower, upper, speed=speed, previous_command=measured_pose)


def check_feedback(pose, previous_command, age, dt):
    pose = np.asarray(pose)
    if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1.)>.01:
        raise ValueError('Invalid measured robot pose')
    if not 0<=age<.2 or not 0<dt<=.1:
        raise ValueError('Robot feedback or loop timing expired')
    distance,angle=pose_error(pose,previous_command)
    if distance>.02 or angle>.12:
        raise ValueError(f'Robot has not followed the previous shared-control command: {distance*1000:.1f} mm, {angle:.3f} rad')


def pose_error(measured, target):
    return (float(np.linalg.norm(measured[:3]-target[:3])),
            float((Rotation.from_quat(measured[3:])*Rotation.from_quat(target[3:]).inv()).magnitude()))


def paced_step(control, stick, dt, mouths, bases, measured):
    """Advance the unchanged controller only as fast as the real arm follows.

    Preview on a copy so a rejected visual target cannot advance the cursor,
    beliefs or blend. Existing hard feedback limits remain unchanged.
    """
    if not np.any(stick):
        return control,control.pose.copy(),None
    distance,angle=pose_error(measured,control.pose)
    if distance>.006 or angle>.04:
        return control,control.pose.copy(),'waiting for robot to follow'
    candidate=deepcopy(control)
    command=candidate.step(stick,dt,mouths,bases)
    distance,angle=pose_error(measured,command)
    if distance>.012 or angle>.08:
        return control,control.pose.copy(),'waiting for a consistent visual target'
    return candidate,command,None


def load_startup_visual_cache(scene):
    """Validate an explicitly supplied observation and preserve its original age."""
    if 'startup_visual_cache' not in scene:
        return None,None,None
    try:
        cache=scene['startup_visual_cache']
        if not isinstance(cache,dict):
            raise ValueError('expected an object')
        mouths=np.array(cache['mouths'],dtype=float,copy=True)
        bases=np.array(cache['bases'],dtype=float,copy=True)
        if (mouths.shape!=(2,3) or bases.shape!=(2,3) or
                not np.isfinite(mouths).all() or not np.isfinite(bases).all()):
            raise ValueError('mouths and bases must be finite 2x3 coordinates')
        if np.any(bases[:,2]>=mouths[:,2]):
            raise ValueError('each base must be below its mouth')
        observed=datetime.fromisoformat(cache['observed_utc'])
        if observed.tzinfo is None or observed.utcoffset()!=timedelta(0):
            raise ValueError('observed_utc must include a UTC timezone')
        provenance=Path(cache['provenance_file'])
        if not provenance.is_absolute() or provenance.suffix.lower()!='.json' or not provenance.is_file():
            raise ValueError('provenance_file must name an existing absolute JSON file')
        expected_hash=cache['provenance_sha256']
        if (not isinstance(expected_hash,str) or len(expected_hash)!=64 or
                any(c not in '0123456789abcdefABCDEF' for c in expected_hash)):
            raise ValueError('provenance_sha256 must contain 64 hexadecimal characters')
        evidence=provenance.read_bytes()
        actual_hash=hashlib.sha256(evidence).hexdigest()
        if actual_hash!=expected_hash.lower():
            raise ValueError('provenance SHA256 does not match')
        json.loads(evidence)
        age=time.time()-observed.timestamp()
        if age<0:
            raise ValueError('observed_utc cannot be in the future')
        received=time.monotonic()-age
        record=dict(observed_utc=cache['observed_utc'],provenance_file=str(provenance),
                    provenance_sha256=actual_hash,age_at_initialization_s=age)
        return (mouths,bases),received,record
    except (KeyError,TypeError,ValueError,OSError,OverflowError) as exc:
        raise ValueError('Invalid startup_visual_cache: '+str(exc)) from exc


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(controller='ReKepLab/ReKep/tulip_control.py:TulipControl',
                   controller_sha256=hashlib.sha256((WORKSPACE/'ReKepLab/ReKep/tulip_control.py').read_bytes()).hexdigest(),
                   physical_gamepad=True, requires_lb=False, mode='live' if args.live else 'input_only',
                   cursor_speed_m_s=args.speed,
                   visual_loss_policy='last_valid_geometry_with_current_stick',
                   commands_sent=0, gripper_commands_sent=0, complete=False)
    try:
        with ExitStack() as resources:
            pad=resources.enter_context(XboxPad(args.device))
            inputs=DirectInput()
            summary['device_name']=pad.name
            log=resources.enter_context((args.output/'trajectory.jsonl').open('x',buffering=1))
            robot=control=monitor=None
            visual_targets=visual_targets_received=None
            if args.live:
                if args.scene is None:
                    raise ValueError('--live requires a current measured scene')
                from franka_client import Franka
                from controller_status import ControllerStatus
                from xbox_teleop import live_workspace
                from pencil_mugs_monitor import SceneMonitor
                scene=json.loads(args.scene.read_text())
                visual_targets,visual_targets_received,cache_source=load_startup_visual_cache(scene)
                if cache_source is not None:
                    summary['startup_visual_cache']=cache_source
                robot=Franka()
                resources.callback(robot.shutdown)
                controller_status=resources.enter_context(ControllerStatus(robot.node))
                lower,upper=live_workspace(robot)
                xyz,quat,age=robot.pose_with_age()
                measured=np.r_[xyz,quat]
                anchor=np.asarray(scene['tcp_pose'])
                if (age>=.2 or np.linalg.norm(anchor[:3]-xyz)>.003 or
                        (Rotation.from_quat(anchor[3:])*Rotation.from_quat(quat).inv()).magnitude()>.02):
                    raise ValueError('Robot changed since the scene was prepared')
                if np.any(xyz<lower) or np.any(xyz>upper):
                    raise ValueError('Controller bounds must include the measured starting pose without clamping')
                control=create_control(scene,measured,lower,upper,args.speed)
                monitor=resources.enter_context(SceneMonitor(scene))
                summary['scene_sha256']=hashlib.sha256(args.scene.read_bytes()).hexdigest()
                summary['insertion_target']=scene['insertion_target']
                controller_status.check()
                print('LIVE_READY: original Two-Vase controller; left stick moves, LB is not required.',flush=True)
            else:
                print('INPUT_READY: physical Xbox left stick; LB ignored; no robot connection.',flush=True)
            start=last=time.monotonic()
            last_print=0.
            while args.duration == 0 or time.monotonic()-start < args.duration:
                tick=time.monotonic()
                stick=inputs.read(pad)
                dt=tick-last
                last=tick
                row=dict(time_s=tick-start,stick=stick.tolist(),lb_required=False)
                if robot is not None:
                    controller_health=controller_status.check()
                    row.update(controller_state=controller_health['state'],
                               controller_status_age_s=controller_health['age_s'])
                    xyz,quat,age=robot.pose_with_age()
                    measured=np.r_[xyz,quat]
                    check_feedback(measured,control.pose,age,max(dt,1e-6))
                    observed=monitor.observe(measured)
                    row.update(measured_pose=measured.tolist(),vision=observed['status'])
                    if observed['valid']:
                        # A monitor may reuse arrays. Keep an independent snapshot
                        # of geometry, never a past stick value or velocity.
                        visual_targets=deepcopy((observed['mouths'],observed['bases']))
                        visual_targets_received=tick
                    row['visual_target_source']=('current' if observed['valid'] else
                                                 'cached' if visual_targets is not None else 'unavailable')
                    row['visual_cache_age_s']=(None if visual_targets_received is None else
                                               tick-visual_targets_received)
                    if np.any(stick):
                        if visual_targets is None:
                            row['output_suppressed']='waiting for the first valid visual update'
                        else:
                            mouths,bases=visual_targets
                            control,command,pacing=paced_step(control,stick,dt,mouths,bases,measured)
                            if pacing is not None:
                                row['pacing']=pacing
                            if np.any(command[:3]<lower) or np.any(command[:3]>upper):
                                raise ValueError('Original controller proposed a target outside the configured workspace')
                            controller_status.check()
                            robot.stream(command[:3],command[3:])
                            summary['commands_sent']+=1
                            row.update(command=command.tolist(),active=int(control.active),
                                       beliefs=control.beliefs.tolist(),locked=control.locked,
                                       u=control.u.tolist(),anchor_command=control.tip_command.tolist())
                log.write(json.dumps(row,allow_nan=False)+'\n')
                if tick-last_print>=.5:
                    status=f'stick={np.round(stick,2).tolist()} | LB not required'
                    if control is not None:
                        status+=f' | target={control.active+1} | locked={control.locked} | {observed["status"]}'
                        if row['visual_target_source']=='cached':
                            status+=f' | cached geometry {row["visual_cache_age_s"]:.1f}s'
                    print(status,flush=True)
                    last_print=tick
                time.sleep(max(0,.02-(time.monotonic()-tick)))
            summary['complete']=True
    except KeyboardInterrupt:
        summary['stopped']='operator_interrupt'
    except (OSError,RuntimeError,ValueError,ImportError,KeyError) as exc:
        summary['error']=str(exc)
    finally:
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2),flush=True)
    return 2 if 'error' in summary else 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--live',action='store_true')
    ap.add_argument('--scene',type=Path)
    ap.add_argument('--device',default='/dev/input/js0')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--duration',type=float,default=0.,help='seconds; 0 keeps the operator session running until stopped')
    ap.add_argument('--speed',type=float,default=.005,help='original virtual-cursor speed in m/s (not TCP speed)')
    args=ap.parse_args()
    if not 0<=args.duration<=600 or not 0<args.speed<=.03:
        ap.error('Use 0 for an ongoing session or up to 600 s, and a positive cursor speed no greater than 0.03 m/s')
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
