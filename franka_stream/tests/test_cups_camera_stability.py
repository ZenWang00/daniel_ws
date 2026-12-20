"""Camera startup regression tests; no RealSense device or ROS connection."""
import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cups.camera import D405, StartupStability, sensor_metadata
from cups.run import Experiment


class StartupStabilityTests(unittest.TestCase):
    def setUp(self):
        self.monitor = StartupStability()
        self.depth = np.full((32, 32), .4, dtype=np.float32)

    def feed(self, number, level=100, metadata=None, depth=None, at=None):
        return self.monitor.observe(number, number*.1 if at is None else at,
            np.full((32, 32, 3), level, dtype=np.uint8),
            self.depth if depth is None else depth, metadata or {})

    def test_initial_bright_frames_are_replaced_by_complete_stable_window(self):
        results = [self.feed(i, 250 if i <= 20 else 100) for i in range(1, 36)]
        self.assertFalse(any(r['ready'] for r in results[:34]))
        self.assertTrue(results[-1]['ready'])
        self.assertEqual(results[-1]['mean_rgb'], [100.]*3)
        self.assertEqual(results[-1]['frames_observed'], 35)

    def test_elapsed_time_and_new_frame_count_are_both_required(self):
        for i in range(1, 41):
            self.assertFalse(self.feed(i, at=i*.01)['ready'])
        # A gap needs a fresh stable window, not just waiting on old samples.
        for i in range(41, 55):
            self.assertFalse(self.feed(i, at=3.+(i-41)*.1)['ready'])
        self.assertTrue(self.feed(55, at=4.4)['ready'])

    def test_elapsed_warmup_alone_cannot_accept_too_few_frames(self):
        for i in range(1, 30):
            self.assertFalse(self.feed(i)['ready'])
        self.assertTrue(self.feed(30)['ready'])

    def test_slow_brightness_drift_is_not_mistaken_for_settling(self):
        for i in range(1, 81):
            result = self.feed(i, level=70+i)
            self.assertFalse(result['ready'])
        self.assertGreater(result['brightness_range'], result['brightness_range_limit'])

    def test_brightness_jump_revokes_ready_until_window_settles_again(self):
        for i in range(1, 31):
            result = self.feed(i)
        self.assertTrue(result['ready'])
        for i in range(31, 45):
            self.assertFalse(self.feed(i, level=160)['ready'])
        self.assertTrue(self.feed(45, level=160)['ready'])

    def test_changing_exposure_blocks_even_when_image_is_constant(self):
        for i in range(1, 61):
            result = self.feed(i, metadata={'color': {'actual_exposure': 1000+20*i}})
            self.assertFalse(result['ready'])
        self.assertFalse(result['metadata_stable'])
        for i in range(61, 76):
            result = self.feed(i, metadata={'color': {'actual_exposure': 2200}})
        self.assertTrue(result['ready'])
        self.assertEqual(result['basis'], 'image_depth_and_metadata')

    def test_auto_exposure_mode_change_blocks_mixed_window(self):
        for i in range(1, 31):
            self.feed(i, metadata={'color': {'auto_exposure': 1}})
        result = self.feed(31, metadata={'color': {'auto_exposure': 0}})
        self.assertFalse(result['ready'])
        self.assertFalse(result['metadata_stable'])

    def test_missing_metadata_uses_recorded_image_depth_fallback(self):
        for i in range(1, 31):
            result = self.feed(i)
        self.assertTrue(result['ready'])
        self.assertEqual(result['metadata_fields'], [])
        self.assertEqual(result['basis'], 'image_and_depth_only')

    def test_metadata_disappearing_requires_a_new_window(self):
        for i in range(1, 31):
            self.feed(i, metadata={'color': {'gain_level': 16}})
        result = self.feed(31)
        self.assertFalse(result['ready'])
        self.assertEqual(result['window_frames'], 1)

    def test_invalid_depth_never_settles_and_clears_previous_window(self):
        for i in range(1, 31):
            self.feed(i)
        invalid = np.full_like(self.depth, np.nan)
        invalid[:, :16] = 0.
        result = self.feed(31, depth=invalid)
        self.assertFalse(result['ready'])
        self.assertEqual(result['valid_depth_fraction'], 0.)
        self.assertEqual(result['window_frames'], 0)
        for i in range(32, 46):
            self.assertFalse(self.feed(i)['ready'])
        self.assertTrue(self.feed(46)['ready'])

    def test_changing_depth_coverage_does_not_settle(self):
        sparse = self.depth.copy()
        sparse[:16] = 0.
        for i in range(1, 41):
            result = self.feed(i, depth=sparse if i % 2 else self.depth)
            self.assertFalse(result['ready'])
        self.assertGreater(result['depth_fraction_range'], result['depth_fraction_range_limit'])

    def test_duplicate_or_older_ids_cannot_count_as_new_samples(self):
        self.feed(1)
        for number in (1, 0):
            with self.assertRaisesRegex(ValueError, 'increasing frame IDs'):
                self.feed(number)
        self.assertEqual(self.monitor.frames, 1)

    def test_bright_but_stable_scene_is_not_rejected_as_an_exposure_error(self):
        for i in range(1, 31):
            result = self.feed(i, level=252)
        self.assertTrue(result['ready'])


class StableFrameSelectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = object.__new__(D405)
        self.camera._lock = threading.Lock()
        self.camera._error = None
        self.frame = dict(frame_id=45, captured_at=100.,
            startup_stability={'ready': True}, arrays={
                'rgb': np.ones((2, 2, 3), dtype=np.uint8),
                'depth': np.full((2, 2), .3),
                'intrinsic': np.eye(3), 'T_base_camera': np.eye(4)})
        self.camera._latest = self.frame

    def test_returns_exact_current_atomic_rgbd_not_a_reconstructed_pair(self):
        with patch('cups.camera.time.monotonic', return_value=100.1):
            for _ in range(5):
                self.assertIs(self.camera.latest_stable(), self.frame)

    def test_stale_or_new_unstable_frame_never_returns_previous_ready_frame(self):
        with patch('cups.camera.time.monotonic', return_value=101.):
            self.assertIsNone(self.camera.latest_stable())
        newer = dict(self.frame, frame_id=46, captured_at=101., startup_stability={'ready': False})
        self.camera._latest = newer
        with patch('cups.camera.time.monotonic', return_value=101.1):
            self.assertIsNone(self.camera.latest_stable())
            self.assertIs(self.camera.latest(), newer)

    def test_capture_error_is_propagated_instead_of_reusing_last_frame(self):
        self.camera._error = RuntimeError('camera disconnected')
        with self.assertRaisesRegex(RuntimeError, 'camera disconnected'):
            self.camera.latest_stable()


class SensorMetadataTests(unittest.TestCase):
    def test_unsupported_fields_keep_hardware_identity_without_sdk_settings(self):
        keys = SimpleNamespace(actual_exposure='exposure', gain_level='gain', auto_exposure='ae')
        class Frame:
            def get_frame_number(self): return 71
            def get_timestamp(self): return 1234.5
            def supports_frame_metadata(self, key): return key != 'ae'
            def get_frame_metadata(self, key):
                if key == 'gain':
                    raise RuntimeError('metadata unavailable')
                return 4500
        with patch.dict('sys.modules', {'pyrealsense2': SimpleNamespace(frame_metadata_value=keys)}):
            result = sensor_metadata(Frame())
        self.assertEqual(result, dict(frame_number=71, timestamp_ms=1234.5, actual_exposure=4500))


class CameraTimeoutTests(unittest.TestCase):
    def test_unstable_camera_timeout_keeps_diagnostics_without_submitting_vision(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(session=directory, headless=True,
                                      bounds_min=[0, -.7, .02], bounds_max=[.85, .7, .9])
            experiment = Experiment(args)
            frame = dict(frame_id=80, captured_at=7., startup_stability={'ready': False},
                sensor_metadata={'color': {'actual_exposure': 9000}}, arrays={
                    'rgb': np.full((8, 8, 3), 250, dtype=np.uint8),
                    'depth': np.ones((8, 8), dtype=np.float32),
                    'intrinsic': np.eye(3), 'T_base_camera': np.eye(4)})
            camera = Mock(manifest={'calibration_sha256': 'fixture'})
            camera.latest.return_value = frame
            experiment.camera = camera
            try:
                with patch.object(experiment, 'wait', side_effect=TimeoutError('not stable')), \
                     patch.object(experiment.vision, 'submit') as submit:
                    with self.assertRaisesRegex(RuntimeError, 'did not stabilize'):
                        experiment.wait_for_camera()
                    submit.assert_not_called()
                record = json.loads((Path(directory)/'camera_unstable_frame.json').read_text())
                self.assertEqual(record['frame_id'], 80)
                self.assertFalse(record['startup_stability']['ready'])
                self.assertFalse((Path(directory)/'initial_frame.json').exists())
                with np.load(Path(directory)/'camera_unstable_rgbd.npz', allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['depth'], frame['arrays']['depth'])
            finally:
                experiment.close()
            camera.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
