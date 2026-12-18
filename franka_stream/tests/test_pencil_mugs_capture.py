from copy import deepcopy
import contextlib
import io
import unittest

from pencil_mugs_capture import parse_args, validate_camera


class CameraMatchTests(unittest.TestCase):
    def setUp(self):
        # Synthetic fixture: public tests never need a physical camera's calibration.
        self.calibration = {
            'camera': {
                'serial': 'synthetic-d405',
                'intrinsics': {
                    'width': 1280, 'height': 720, 'fx': 900., 'fy': 900.,
                    'ppx': 640., 'ppy': 360.,
                    'distortion_model': 'distortion.inverse_brown_conrady',
                    'coeffs': [0., 0., 0., 0., 0.],
                },
            },
            'frames': {'camera': 'color_optical', 'base': 'base'},
            'translation_unit': 'm',
            'T_base_camera': [[1., 0., 0., 0.], [0., 1., 0., 0.],
                              [0., 0., 1., 0.], [0., 0., 0., 1.]],
            'physical_accuracy_verified': False,
        }

    def test_original_camera_matches_without_promoting_provisional_calibration(self):
        before = deepcopy(self.calibration)
        validate_camera(self.calibration, self.calibration['camera']['serial'],
                        self.calibration['camera']['intrinsics'])
        self.assertEqual(self.calibration, before)
        self.assertFalse(self.calibration['physical_accuracy_verified'])

    def test_other_camera_resolution_distortion_or_transform_is_rejected(self):
        for field, value in [('width', 640), ('distortion_model', 'distortion.none'), ('fx', 600.)]:
            intrinsics = deepcopy(self.calibration['camera']['intrinsics'])
            intrinsics[field] = value
            with self.assertRaises(ValueError):
                validate_camera(self.calibration, self.calibration['camera']['serial'], intrinsics)
        with self.assertRaises(ValueError):
            validate_camera(self.calibration, 'other-camera', self.calibration['camera']['intrinsics'])
        self.calibration['T_base_camera'][0][0] = 10.
        with self.assertRaises(ValueError):
            validate_camera(self.calibration, self.calibration['camera']['serial'],
                            self.calibration['camera']['intrinsics'])

    def test_local_reader_cli_keeps_passive_source_and_validates_path(self):
        args = parse_args(['--output', '/tmp/new-evidence', '--robot-source', 'local'])
        self.assertEqual(args.robot_source, 'local')
        self.assertEqual(args.robot_frame, 'base')
        self.assertEqual(args.local_reader, '/opt/daniel/bin/robot_state_reader')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(['--output', '/tmp/new-evidence', '--robot-source', 'local',
                        '--local-reader', 'relative-path'])


if __name__ == '__main__':
    unittest.main()
