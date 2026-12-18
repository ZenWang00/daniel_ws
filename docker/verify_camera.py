#!/usr/bin/env python3
"""Finite D405 RGB-D check. Opens only the camera; no ROS or robot connection."""
import argparse
import json
from pathlib import Path
import sys


def capture(rs, np, frames, serial=None):
    pipeline, config = rs.pipeline(), rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    started = False
    try:
        profile = pipeline.start(config)
        started = True
        device = profile.get_device()
        print('Reading D405 color/depth frames...', flush=True)
        for _ in range(15):
            pipeline.wait_for_frames(5000)
        color_ids, depth_ids = set(), set()
        for _ in range(frames):
            sample = pipeline.wait_for_frames(5000)
            color_frame, depth_frame = sample.get_color_frame(), sample.get_depth_frame()
            if not color_frame or not depth_frame:
                raise RuntimeError('Missing color or depth frame')
            color = np.asanyarray(color_frame.get_data()).copy()
            depth = np.asanyarray(depth_frame.get_data()).copy()
            if color.shape != (720, 1280, 3) or color.dtype != np.uint8:
                raise RuntimeError(f'Unexpected color frame: {color.shape}, {color.dtype}')
            if depth.shape != (720, 1280) or depth.dtype != np.uint16:
                raise RuntimeError(f'Unexpected depth frame: {depth.shape}, {depth.dtype}')
            color_ids.add(color_frame.get_frame_number())
            depth_ids.add(depth_frame.get_frame_number())
        if len(color_ids) < 2 or len(depth_ids) < 2:
            raise RuntimeError('Color/depth frame numbers did not advance')
        report = {
            'camera': device.get_info(rs.camera_info.name),
            'serial': device.get_info(rs.camera_info.serial_number),
            'frames_sampled': frames,
            'unique_color_frames': len(color_ids),
            'unique_depth_frames': len(depth_ids),
            'color_size': [1280, 720],
            'depth_size': [1280, 720],
            'depth_scale_m': device.first_depth_sensor().get_depth_scale(),
            'nonzero_depth_percent': round(100 * np.count_nonzero(depth) / depth.size, 2),
        }
        return color, depth, report
    finally:
        if started:
            pipeline.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--serial', help='Optional camera serial; normally selected by station.py device mapping')
    parser.add_argument('--output', type=Path, default=Path('tmp/daniel-station/camera-check'),
                        help='Directory for color.png, depth.png, depth-preview.png and report.json; replaces prior check files')
    args = parser.parse_args(argv)
    if not 2 <= args.frames <= 300:
        parser.error('--frames must be between 2 and 300')
    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs

        color, depth, report = capture(rs, np, args.frames, args.serial)
        depth_preview = cv2.applyColorMap(
            cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
            cv2.COLORMAP_TURBO)
        depth_preview[depth == 0] = 0
        args.output.mkdir(parents=True, exist_ok=True)
        for name, array in [('color.png', color), ('depth.png', depth), ('depth-preview.png', depth_preview)]:
            if not cv2.imwrite(str(args.output / name), array):
                raise RuntimeError(f'Could not write {name}')
        report['stream_check'] = 'passed'
        report['output'] = str(args.output)
        if report['nonzero_depth_percent'] == 0:
            report['depth_note'] = ('Frames arrived, but the last depth image contains only zeros. '
                                    'Check the scene and camera working distance before using depth.')
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        print('D405_STREAM_OK', flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f'D405_CHECK_FAILED: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
