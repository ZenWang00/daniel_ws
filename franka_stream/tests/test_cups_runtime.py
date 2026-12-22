import importlib.util
from array import array
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import unittest.mock
from unittest.mock import patch

import numpy as np

from cups.camera import rectification_map, raster_depth
from cups.display import project, input_mapping, input_axis_pixels, render
from cups.input import InputGate, CupPad, EVENT, BUTTON, AXIS, INIT, BTN_SOUTH, BTN_EAST, BTN_TL
from cups.ipc import WorkerClient, WorkerError, serve
from cups.run import observation, usable_observation, load_api_config, Experiment, main


class CameraGeometryTests(unittest.TestCase):
    def test_native_depth_z_buffer_rejects_invalid_and_keeps_nearest(self):
        k = np.array([[10, 0, 2], [0, 10, 2], [0, 0, 1.]])
        points = [[0, 0, 2], [0, 0, 1], [0, 0, -1], [np.nan, 0, 1], [20, 0, 1]]
        depth = raster_depth(points, k, (5, 5))
        self.assertEqual(depth[2, 2], 1.)
        self.assertEqual(np.count_nonzero(depth), 1)

    def test_zero_distortion_rectification_is_identity(self):
        i = dict(height=10, width=12, fx=10., fy=11., ppx=4., ppy=3.,
                 distortion_model='distortion.inverse_brown_conrady', coeffs=[0.]*5)
        x, y = rectification_map(i)
        yy, xx = np.indices((10, 12))
        np.testing.assert_allclose(x, xx, atol=1e-6)
        np.testing.assert_allclose(y, yy, atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec('pyrealsense2'), 'SDK projection comparison needs pyrealsense2')
    def test_inverse_brown_rectification_matches_actual_sdk_projection(self):
        import pyrealsense2 as rs
        i = dict(height=40, width=60, fx=40., fy=41., ppx=30., ppy=20.,
                 distortion_model='distortion.inverse_brown_conrady', coeffs=[-.05, .04, .001, -.002, -.01])
        native = rs.intrinsics()
        for key in ('height', 'width', 'fx', 'fy', 'ppx', 'ppy', 'coeffs'):
            setattr(native, key, i[key])
        native.model = rs.distortion.inverse_brown_conrady
        x, y = rectification_map(i)
        for row, col in [(0, 0), (20, 30), (39, 59), (10, 50)]:
            ray = [(col-i['ppx'])/i['fx'], (row-i['ppy'])/i['fy'], 1.]
            expected = rs.rs2_project_point_to_pixel(native, ray)
            np.testing.assert_allclose([x[row, col], y[row, col]], expected, atol=2e-5)

    def test_projection_uses_inverse_extrinsic_and_hides_behind_camera(self):
        t = np.eye(4)
        t[:3, 3] = [1., 2., 3.]
        k = np.array([[100, 0, 50], [0, 100, 60], [0, 0, 1.]])
        uv, valid = project([[1., 2., 4.], [1., 2., 2.]], k, t)
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_allclose(uv[0], [50, 60])
        self.assertTrue(np.isnan(uv[1]).all())

    def test_input_axes_use_controller_mapping_not_wrist(self):
        t = np.eye(4)
        mapping = input_mapping(t)
        np.testing.assert_array_equal(mapping, np.eye(2))
        np.testing.assert_array_equal(input_axis_pixels(np.eye(3), t, mapping), np.eye(2))

    def test_renderer_handles_five_cups_and_missing_point(self):
        k = np.array([[100, 0, 320], [0, 100, 240], [0, 0, 1.]])
        frame = dict(arrays=dict(rgb=np.zeros((480, 640, 3), np.uint8), intrinsic=k, T_base_camera=np.eye(4)))
        points = np.array([[i*.1, 0, 1.] for i in range(5)])
        points[3] = np.nan
        image = render(frame, ids=list(range(5)), points=points, confidence=[.2]*5)
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertGreater(np.count_nonzero(image), 500)

    def test_an_outline_costs_one_drawing_call(self):
        import cv2
        k = np.array([[100, 0, 320], [0, 100, 240], [0, 0, 1.]])
        frame = dict(arrays=dict(rgb=np.zeros((480, 640, 3), np.uint8), intrinsic=k, T_base_camera=np.eye(4)))
        angle = np.linspace(0, 2*np.pi, 25)
        ring = np.column_stack((.5*np.cos(angle), .5*np.sin(angle), np.ones(25)))
        behind = ring*[1., 1., -1.]
        with unittest.mock.patch.object(cv2, 'polylines', wraps=cv2.polylines) as drawn:
            image = render(frame, outlines=[ring, behind])
        self.assertEqual(drawn.call_count, 1)
        self.assertTrue(image[240, 370].any() and image[190, 320].any())


class GamepadGateTests(unittest.TestCase):
    def test_centering_required_and_a_is_a_fresh_edge_without_lb(self):
        gate = InputGate()
        blocked = gate.update([1, 0], False, True)
        self.assertFalse(blocked['enabled'])
        np.testing.assert_array_equal(blocked['stick'], [0, 0])
        self.assertTrue(gate.update([0, 0], False, True)['enabled'])
        self.assertFalse(gate.update([0, 0], False, True)['a_pressed'])
        gate.update([0, 0], False, False)
        self.assertTrue(gate.update([0, 0], False, True)['a_pressed'])
        self.assertFalse(gate.update([0, 0], False, True)['a_pressed'])

    def test_original_deadzone_and_right_forward_order(self):
        gate = InputGate()
        gate.update([0, 0], False, False)
        output = gate.update([.55, -.55], False, False)
        np.testing.assert_allclose(output['stick'], [.5, -.5])
        np.testing.assert_array_equal(gate.update([.09, -.1], True, False)['stick'], [0, 0])

    def test_lb_can_stay_held_or_toggle_without_changing_input(self):
        gate = InputGate()
        self.assertTrue(gate.update([0, 0], True, False)['enabled'])
        for lb in (True, False, True, False):
            output = gate.update([.55, -.55], lb, False)
            self.assertTrue(output['enabled'])
            self.assertFalse(output['reset'])
            np.testing.assert_allclose(output['stick'], [.5, -.5])
        self.assertTrue(gate.update([0, 0], False, True)['a_pressed'])

    def test_resync_requires_neutral_and_does_not_trigger_held_a(self):
        gate = InputGate()
        gate.update([0, 0], False, False)
        self.assertFalse(gate.update([1, 0], False, True, reset=True, edge=True)['enabled'])
        self.assertFalse(gate.update([1, 0], False, True)['enabled'])
        output = gate.update([0, 0], False, True)
        self.assertTrue(output['enabled'])
        self.assertFalse(output['a_pressed'])
        gate.update([0, 0], False, False)
        self.assertTrue(gate.update([0, 0], False, True)['a_pressed'])

    def test_short_a_tap_in_one_read_is_preserved_without_lb(self):
        gate = InputGate()
        gate.update([0, 0], False, False)
        self.assertTrue(gate.update([0, 0], False, False, edge=True)['a_pressed'])
        self.assertFalse(gate.update([0, 0], False, False, edge=False)['a_pressed'])

    def test_b_requires_release_then_fresh_edge_but_not_centered_stick(self):
        gate = InputGate()
        self.assertFalse(gate.update([1, 0], False, False, b=True)['b_pressed'])
        self.assertFalse(gate.update([1, 0], False, False, b=True)['b_pressed'])
        gate.update([1, 0], False, False, b=False)
        output = gate.update([1, 0], False, False, b=True)
        self.assertTrue(output['b_pressed'])
        self.assertTrue(output['b'])
        self.assertFalse(output['enabled'])
        self.assertFalse(output['a_pressed'])
        self.assertFalse(gate.update([1, 0], True, False, b=True)['b_pressed'])

    def test_resync_discards_b_edge_and_requires_new_release(self):
        gate = InputGate()
        gate.update([0, 0], False, False)
        self.assertFalse(gate.update([0, 0], False, False, b=True,
                                     reset=True, b_edge=True)['b_pressed'])
        self.assertFalse(gate.update([0, 0], False, False, b=True)['b_pressed'])
        gate.update([0, 0], False, False, b=False)
        self.assertTrue(gate.update([0, 0], False, False, b=True)['b_pressed'])

    def test_b_device_index_comes_from_linux_button_code(self):
        data = {0x13: b'Xbox\0', 0x11: bytes([2]), 0x32: bytes([0, 1]),
                0x12: bytes([4]), 0x34: array('H', [BTN_TL, 0x133, BTN_EAST, BTN_SOUTH]).tobytes()}
        with patch('cups.input.os.open', return_value=123), \
             patch('cups.input.os.close'), \
             patch('cups.input._joystick_info', side_effect=lambda fd, code, size: data[code]):
            with CupPad('unused') as pad:
                self.assertEqual((pad._a, pad._b, pad._lb), (3, 2, 0))

    def test_real_event_batch_preserves_b_tap_without_repeating_it(self):
        pad = CupPad('unused')
        pad.fd = 123
        pad._x, pad._y, pad._a, pad._b, pad._lb = 0, 1, 0, 2, 4
        pad.axes, pad.buttons = {0: 0., 1: 0.}, {0: False, 2: False, 4: False}
        pad._in_init = False
        pad.gate.update([0, 0], False, False, b=False)
        batch = EVENT.pack(1, 1, BUTTON, 2) + EVENT.pack(2, 0, BUTTON, 2)
        with patch('cups.input.os.read', side_effect=[batch, BlockingIOError()]):
            output = pad.read()
        self.assertTrue(output['b_pressed'])
        self.assertFalse(output['b'])
        self.assertFalse(output['a_pressed'])
        with patch('cups.input.os.read', side_effect=BlockingIOError()):
            self.assertFalse(pad.read()['b_pressed'])

    def test_device_init_with_b_held_does_not_request_replan(self):
        pad = CupPad('unused')
        pad.fd = 123
        pad._x, pad._y, pad._a, pad._b, pad._lb = 0, 1, 0, 2, 4
        pad.axes, pad.buttons = {}, {}
        pad._in_init = False
        batch = (EVENT.pack(1, 0, BUTTON | INIT, 0)
                 + EVENT.pack(2, 1, BUTTON | INIT, 2)
                 + EVENT.pack(3, 0, BUTTON | INIT, 4)
                 + EVENT.pack(4, 0, AXIS | INIT, 0)
                 + EVENT.pack(5, 0, AXIS | INIT, 1))
        with patch('cups.input.os.read', side_effect=[batch, BlockingIOError()]):
            output = pad.read()
        self.assertTrue(output['reset'])
        self.assertFalse(output['b_pressed'])
        with patch('cups.input.os.read', side_effect=BlockingIOError()):
            self.assertFalse(pad.read()['b_pressed'])

    def test_real_event_batch_ignores_lb_release_and_accepts_a(self):
        pad = CupPad('unused')
        pad.fd = 123
        pad._x, pad._y, pad._a, pad._b, pad._lb = 0, 1, 0, 2, 4
        pad.axes, pad.buttons = {0: 0., 1: 0.}, {0: False, 2: False, 4: False}
        pad._in_init = False
        pad.gate.update([0, 0], False, False)
        batch = (EVENT.pack(1, 18022, AXIS, 0) + EVENT.pack(2, 1, BUTTON, 4)
                 + EVENT.pack(3, 0, BUTTON, 4) + EVENT.pack(4, 1, BUTTON, 0))
        with patch('cups.input.os.read', side_effect=[batch, BlockingIOError()]):
            output = pad.read()
        self.assertTrue(output['enabled'])
        self.assertTrue(output['a_pressed'])
        self.assertFalse(output['reset'])
        self.assertFalse(output['lb'])
        self.assertGreater(output['stick'][0], .49)
        with patch('cups.input.os.read', return_value=b''):
            with self.assertRaises(OSError):
                pad.read()


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(frame_id=3, captured_at=10., arrays=dict(depth=np.ones((2, 2))))
        self.response = dict(payload=dict(frame_id=3, captured_at=10., ids=[4]),
                             arrays=dict(points=np.zeros((1, 3)), masks=np.ones((1, 2, 2), dtype=bool)))

    def test_binds_result_to_source_frame_not_latest(self):
        sample = observation(self.frame, self.response, [4])
        self.assertTrue(usable_observation(sample))
        changed = dict(self.frame, frame_id=4)
        with self.assertRaises(ValueError):
            observation(changed, self.response, [4])

    def test_identity_or_capture_time_cannot_change(self):
        with self.assertRaises(ValueError):
            observation(self.frame, self.response, [5])
        self.response['payload']['captured_at'] += .01
        with self.assertRaises(ValueError):
            observation(self.frame, self.response, [4])

    def test_missing_point_blocks_new_attempt_but_not_rendering(self):
        self.response['arrays']['points'][:] = np.nan
        self.assertFalse(usable_observation(observation(self.frame, self.response, [4])))

    def test_api_file_rejects_arbitrary_settings(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'config'
            p.write_text('UNEXPECTED=1\n')
            with self.assertRaises(ValueError):
                load_api_config(p)

    def test_mask_model_setting_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'config'
            path.write_text('MASK_SELECTION_MODEL=gpt-6-luna\nCUPS_MODEL=gpt-6-astra\n')
            with patch.dict('os.environ', {'MASK_SELECTION_MODEL': 'environment-model'}):
                values = load_api_config(path)
            self.assertEqual(values['MASK_SELECTION_MODEL'], 'environment-model')
            self.assertEqual(values['CUPS_MODEL'], 'gpt-6-astra')

    def test_grasp_response_cannot_be_reused_for_another_snapshot(self):
        Experiment.validate_detection(self.frame, self.response)
        self.response['payload']['frame_id'] = 4
        with self.assertRaises(ValueError):
            Experiment.validate_detection(self.frame, self.response)

    def test_check_mode_disables_gui_without_requiring_a_second_flag(self):
        with patch('cups.run.Experiment') as factory, patch('cups.run.signal.signal'):
            self.assertEqual(main(['--session', '/tmp/test', '--calibration', 'unused', '--check']), 0)
            self.assertTrue(factory.call_args.args[0].headless)
            factory.return_value.check.assert_called_once()
            factory.return_value.close.assert_called_once()


class IPCIntegrationTests(unittest.TestCase):
    def exchange(self, handler, arrays):
        with tempfile.TemporaryDirectory() as d:
            worker = threading.Thread(target=serve, args=(d, 'vision', handler), daemon=True)
            worker.start()
            client = WorkerClient(d, 'vision', timeout=2)
            try:
                client.submit('test', dict(frame_id=2), arrays)
                end = time.monotonic()+3
                while time.monotonic() < end:
                    result = client.poll()
                    if result is not None:
                        return result
                    time.sleep(.005)
                self.fail('IPC did not finish')
            finally:
                client.close()
                (Path(d)/'stop').touch()
                worker.join(timeout=2)

    def test_numeric_array_roundtrip_with_nan_points(self):
        array = np.array([[np.nan, 2., 3.]], dtype=np.float32)
        result = self.exchange(lambda op, payload, arrays: (payload, arrays), dict(points=array))
        np.testing.assert_equal(result['arrays']['points'], array)
        self.assertEqual(result['payload']['frame_id'], 2)

    def test_worker_failure_is_returned_not_a_successful_empty_result(self):
        def fail(*args):
            raise ValueError('invalid calibration')
        with self.assertRaisesRegex(WorkerError, 'invalid calibration'):
            self.exchange(fail, {})

    def test_second_request_cannot_replace_inflight_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            client = WorkerClient(d, 'grasp')
            try:
                client.submit('detect', {}, dict(cloud=np.zeros((1, 3))))
                with self.assertRaises(RuntimeError):
                    client.submit('detect', {}, dict(cloud=np.ones((1, 3))))
            finally:
                client.close()


if __name__ == '__main__':
    unittest.main()
