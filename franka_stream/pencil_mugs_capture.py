#!/usr/bin/env python3
"""Read-only RGB-D / stationary wrist capture for an already-held pencil.

Run from the thesis workspace with .venv-d405/bin/python. This program never
imports Franka's command client. Native depth points are transformed into the
color optical frame before applying the frozen camera-to-base calibration.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE / 'camera_calibration'))
from capture_marker import LocalRobotObserver, SSHRobotObserver, RobotObserver, frame_metadata
from transform_points import transform_points
from xbox_input import XboxPad

BASELINE = WORKSPACE / 'camera_calibration/baselines/d405_franka_mount03_5poses_v1/calibration.json'


def intrinsics_record(profile):
    i = profile.as_video_stream_profile().get_intrinsics()
    return dict(width=i.width, height=i.height, fx=i.fx, fy=i.fy, ppx=i.ppx,
                ppy=i.ppy, distortion_model=str(i.model), coeffs=list(i.coeffs))


def validate_camera(calibration, serial, intrinsics):
    """A matching camera is necessary, but cannot prove an unchanged mount."""
    if serial != calibration['camera']['serial']:
        raise ValueError('Camera serial differs from the calibration')
    expected = calibration['camera']['intrinsics']
    for key in ('width', 'height', 'distortion_model'):
        if intrinsics[key] != expected[key]:
            raise ValueError(f'Color camera {key} differs from the calibration')
    for key in ('fx', 'fy', 'ppx', 'ppy', 'coeffs'):
        if not np.allclose(intrinsics[key], expected[key], rtol=0, atol=1e-6):
            raise ValueError(f'Color camera {key} differs from the calibration')
    transform_points(calibration, [[0., 0., 0.]])  # Validate frames, units and rigid transform.


def capture(args):
    import cv2
    import pyrealsense2 as rs

    args.output.mkdir(parents=True, exist_ok=False)
    payload = args.calibration.read_bytes()
    calibration = json.loads(payload)
    report = dict(schema_version=1, purpose='held pencil and two mugs preparation',
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  motion_commands_sent=False, motion_ready=False,
                  calibration_sha256=hashlib.sha256(payload).hexdigest(),
                  calibration=calibration, frames=[], errors=[])
    pipeline, robot, started = rs.pipeline(), None, False
    try:
        with XboxPad(args.device) as pad:
            sticks, held, reset = pad.read()
            report['xbox'] = dict(name=pad.name, device=args.device,
                                  sticks=list(sticks), lb=held, reset=reset)
        if args.robot_source != 'none':
            if args.robot_source == 'local':
                robot = LocalRobotObserver(args)
            elif args.robot_source == 'ssh':
                robot = SSHRobotObserver(args)
            else:
                robot = RobotObserver(args.robot_frame)
            robot.wait_for_history(5.)
        config = rs.config()
        config.enable_device(calibration['camera']['serial'])
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        profile = pipeline.start(config)
        started = True
        serial = profile.get_device().get_info(rs.camera_info.serial_number)
        color_profile = profile.get_stream(rs.stream.color)
        depth_profile = profile.get_stream(rs.stream.depth)
        ci, di = intrinsics_record(color_profile), intrinsics_record(depth_profile)
        validate_camera(calibration, serial, ci)
        extrinsic = depth_profile.get_extrinsics_to(color_profile)
        rotation = np.array(extrinsic.rotation).reshape(3, 3, order='F')
        translation = np.array(extrinsic.translation)
        report['camera'] = dict(serial=serial, color_intrinsics=ci, depth_intrinsics=di,
            depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale(),
            depth_to_color_rotation=rotation.tolist(), depth_to_color_translation_m=translation.tolist(),
            points_frame='color_optical', point_unit='m',
            uv_convention='SDK normalized color texture coordinates; multiply by image width/height')
        for _ in range(60):
            pipeline.wait_for_frames(3000)
        pointcloud = rs.pointcloud()
        capture_start = time.monotonic()
        for index in range(args.frames):
            frames = pipeline.wait_for_frames(3000)
            received = time.monotonic()
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                raise RuntimeError('Missing color or depth frame')
            cm, dm = frame_metadata(color), frame_metadata(depth)
            if cm['timestamp_domain'] != dm['timestamp_domain']:
                raise ValueError('RGB and depth timestamps have different clock domains')
            if abs(cm['timestamp_ms'] - dm['timestamp_ms']) > 20.:
                raise ValueError('RGB-D capture skew exceeds 20 ms')
            pointcloud.map_to(color)
            cloud = pointcloud.calculate(depth)
            xyz_depth = np.asanyarray(cloud.get_vertices()).view(np.float32).reshape(-1, 3).copy()
            uv = np.asanyarray(cloud.get_texture_coordinates()).view(np.float32).reshape(-1, 2).copy()
            valid = np.isfinite(xyz_depth).all(axis=1) & (xyz_depth[:, 2] > 0)
            xyz_color = xyz_depth @ rotation.T + translation
            xyz_color[~valid] = np.nan
            prefix = f'frame_{index:02d}'
            rgb_file = prefix + '_color.png'
            if not cv2.imwrite(str(args.output / rgb_file), np.asanyarray(color.get_data())):
                raise OSError('Could not save color image')
            np.save(args.output / (prefix + '_depth_z16.npy'), np.asanyarray(depth.get_data()))
            np.save(args.output / (prefix + '_points_color.npy'), xyz_color.astype(np.float32))
            np.save(args.output / (prefix + '_color_uv.npy'), uv)
            report['frames'].append(dict(index=index, color=cm, depth=dm,
                received_monotonic_s=received, color_file=rgb_file,
                depth_file=prefix + '_depth_z16.npy', points_file=prefix + '_points_color.npy',
                uv_file=prefix + '_color_uv.npy', valid_point_count=int(valid.sum())))
        capture_end = time.monotonic()
        if robot is not None:
            report['robot'] = robot.evaluate(capture_start, capture_end,
                                              report['frames'][0]['received_monotonic_s'])
            report['errors'].extend(report['robot']['errors'])
            with robot.lock:
                samples = list(robot.samples)
            (args.output / 'robot_samples.json').write_text(json.dumps(samples, indent=2, allow_nan=False) + '\n')
        else:
            report['robot'] = dict(valid=False, source='not requested')
        report['capture_valid'] = not report['errors']
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        report['errors'].append(str(exc))
        report['capture_valid'] = False
    finally:
        if started:
            pipeline.stop()
        if robot is not None:
            robot.close()
        report['asset_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sorted(args.output.iterdir()) if path.is_file()}
        (args.output / 'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), capture_valid=report.get('capture_valid', False),
        robot_pair_valid=report.get('robot', {}).get('valid', False),
        motion_ready=False, errors=report['errors']), indent=2))
    return 0 if report.get('capture_valid') else 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory')
    parser.add_argument('--calibration', type=Path, default=BASELINE)
    parser.add_argument('--device', default='/dev/input/js0')
    parser.add_argument('--frames', type=int, default=5)
    parser.add_argument('--robot-source', choices=('none', 'ssh', 'ros', 'local'), default='none')
    parser.add_argument('--robot-frame', default='base')
    parser.add_argument('--ssh-host', default='franka@192.168.50.1')
    parser.add_argument('--ssh-control-path', default=str(Path.home() / '.ssh/franka-stream-%r@%h:%p'))
    parser.add_argument('--remote-reader', default='/tmp/d405-calibration/robot_state_reader')
    parser.add_argument('--local-reader', default='/opt/daniel/bin/robot_state_reader')
    parser.add_argument('--robot-ip', default='172.16.0.2')
    parser.add_argument('--reader-duration-s', type=float, default=30.)
    args = parser.parse_args(argv)
    if not 1 <= args.frames <= 20 or not 15 <= args.reader_duration_s <= 120:
        parser.error('Use 1-20 frames and a reader duration of 15-120 seconds')
    if args.ssh_host.startswith('-') or not args.remote_reader.startswith('/'):
        parser.error('Invalid SSH host or reader path')
    if args.robot_source == 'local' and not Path(args.local_reader).is_absolute():
        parser.error('Local reader must be an absolute path')
    if args.robot_frame != 'base':
        parser.error('This frozen calibration uses the measured libfranka base frame')
    return args


def main(argv=None):
    return capture(parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
