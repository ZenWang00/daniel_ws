"""Exercise the real capture loop with frames supplied by a fake SDK."""
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cups.camera import D405, sensor_metadata


SDK = SimpleNamespace(frame_metadata_value=SimpleNamespace(
    actual_exposure='actual_exposure', gain_level='gain_level', auto_exposure='auto_exposure'))


class Frame:
    def __init__(self, number, timestamp=100., domain='hardware', rgb=None, z=1.,
                 metadata=None, failed_metadata=()):
        self.number = number
        self.timestamp = timestamp
        self.domain = domain
        self.rgb = np.broadcast_to(np.array(rgb or [10, 20, 30], dtype=np.uint8), (2, 2, 3)).copy()
        self.z = z
        self.metadata = dict(metadata or {})
        self.failed_metadata = set(failed_metadata)

    def get_frame_number(self):
        return self.number

    def get_timestamp(self):
        return self.timestamp

    def get_frame_timestamp_domain(self):
        return self.domain

    def get_data(self):
        return self.rgb

    def supports_frame_metadata(self, name):
        return name in self.metadata or name in self.failed_metadata

    def get_frame_metadata(self, name):
        if name in self.failed_metadata:
            raise RuntimeError('metadata unavailable on this backend')
        return self.metadata[name]


class FrameSet:
    def __init__(self, color, depth):
        self.color, self.depth = color, depth

    def get_color_frame(self):
        return self.color

    def get_depth_frame(self):
        return self.depth


class PointCloud:
    def __init__(self):
        self.received = []

    def calculate(self, depth):
        self.received.append(depth)
        vertices = np.array([[0., 0., depth.z]], dtype=np.float32)
        return SimpleNamespace(get_vertices=lambda: vertices)


class Pipeline:
    def __init__(self, camera, frames):
        self.camera = camera
        self.frames = iter(frames)
        self.published = []

    def wait_for_frames(self, timeout):
        latest = self.camera._latest
        if latest is not None and (not self.published or latest is not self.published[-1]):
            self.published.append(latest)
        try:
            return next(self.frames)
        except StopIteration:
            # Simulate a requested shutdown once every supplied frame was read.
            self.camera._stop.set()
            raise RuntimeError('fake stream finished')


def capture(frames):
    # Bypass only hardware opening/calibration loading, then use D405._loop.
    camera = object.__new__(D405)
    camera._stop = threading.Event()
    camera._lock = threading.Lock()
    camera._latest = camera._error = None
    camera._pointcloud = PointCloud()
    camera._depth_rotation = np.eye(3)
    camera._depth_translation = np.zeros(3)
    camera._intrinsic = np.eye(3)
    camera.calibration = {'T_base_camera': np.eye(4)}
    rows, columns = np.indices((2, 2), dtype=np.float32)
    camera._map = columns, rows
    camera._pipeline = Pipeline(camera, frames)
    with patch.dict(sys.modules, {'pyrealsense2': SDK}):
        camera._loop()
    return camera


class CaptureLoopTests(unittest.TestCase):
    def test_repeated_sdk_frames_do_not_publish_or_advance_stability(self):
        first = FrameSet(Frame(10, rgb=[10, 20, 30]), Frame(20, z=1.))
        repeated_color = FrameSet(Frame(10, rgb=[40, 50, 60]), Frame(21, z=2.))
        repeated_depth = FrameSet(Frame(11, rgb=[70, 80, 90]), Frame(20, z=3.))
        second = FrameSet(Frame(11, rgb=[100, 110, 120]), Frame(21, z=4.))
        camera = capture([first, repeated_color, repeated_depth, second])
        self.assertIsNone(camera._error)
        published = camera._pipeline.published
        self.assertEqual([frame['frame_id'] for frame in published], [1, 2])
        self.assertEqual([frame['startup_stability']['frames_observed'] for frame in published], [1, 2])
        self.assertEqual(camera._pointcloud.received, [first.depth, second.depth])
        for frame, expected_rgb, expected_z in zip(published, ([30, 20, 10], [120, 110, 100]), (1., 4.)):
            np.testing.assert_array_equal(frame['arrays']['rgb'][0, 0], expected_rgb)
            self.assertEqual(frame['arrays']['depth'][0, 0], expected_z)
            self.assertTrue(all(not value.flags.writeable for value in frame['arrays'].values()))
        self.assertEqual(published[-1]['sensor_metadata']['color']['frame_number'], 11)
        self.assertEqual(published[-1]['sensor_metadata']['depth']['frame_number'], 21)

    def test_mismatched_timestamp_domains_or_skew_still_stop_capture(self):
        cases = [
            (Frame(1, domain='system'), Frame(1), 'timestamp domains differ'),
            (Frame(1, timestamp=100.), Frame(1, timestamp=121.), 'skew exceeds 20 ms'),
        ]
        for color, depth, message in cases:
            with self.subTest(message=message):
                camera = capture([FrameSet(color, depth)])
                self.assertIsInstance(camera._error, RuntimeError)
                self.assertIn(message, str(camera._error))
                self.assertIsNone(camera._latest)
                self.assertEqual(camera._pointcloud.received, [])


class SensorMetadataTests(unittest.TestCase):
    def read(self, frame):
        with patch.dict(sys.modules, {'pyrealsense2': SDK}):
            return sensor_metadata(frame)

    def test_unsupported_optional_fields_keep_frame_identity(self):
        self.assertEqual(self.read(Frame(42, timestamp=123.5)),
                         {'frame_number': 42, 'timestamp_ms': 123.5})

    def test_supported_exposure_gain_and_auto_exposure_are_preserved(self):
        values = {'actual_exposure': 8000, 'gain_level': 16, 'auto_exposure': 1}
        self.assertEqual(self.read(Frame(42, metadata=values)),
                         dict(frame_number=42, timestamp_ms=100., **values))

    def test_runtime_error_for_one_metadata_field_does_not_drop_others(self):
        result = self.read(Frame(42, metadata={'actual_exposure': 8000, 'auto_exposure': 1},
                                 failed_metadata=['gain_level']))
        self.assertEqual(result, dict(frame_number=42, timestamp_ms=100.,
                                      actual_exposure=8000, auto_exposure=1))


if __name__ == '__main__':
    unittest.main()
