import importlib.util
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location('calibration_station', Path(__file__).resolve().parents[1] / 'station.py')
station = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(station)


class CalibrationLauncherTests(unittest.TestCase):
    def environment(self, folder):
        return {'DANIEL_CACHE_DIR': str(Path(folder) / 'cache'),
                'DANIEL_ROBOT_PC_IP': '192.168.50.1', 'ROBOT_IP': '172.16.0.2',
                'DANIEL_D405_SERIAL': 'camera-123'}

    def test_camera_only_mapping_does_not_require_a_gamepad(self):
        env = {}
        with patch.object(station, 'discover_d405', return_value=[{'serial': 'abc', 'device': '/dev/null'}]), \
             patch.object(station, 'discover_gamepads') as pads, \
             patch.object(station, 'select_gamepad') as select:
            argv = station.compose_prefix(env, camera_only=True)
        pads.assert_not_called()
        select.assert_not_called()
        self.assertIn(str(station.HERE / 'compose.camera.yaml'), argv)
        self.assertNotIn(str(station.HERE / 'compose.devices.yaml'), argv)
        self.assertNotIn('DANIEL_XBOX_DEVICE', env)
        self.assertEqual(env['DANIEL_D405_SERIAL'], 'abc')

    def test_calibrate_uses_host_relay_camera_gui_and_literal_arguments(self):
        with tempfile.TemporaryDirectory() as folder:
            env = self.environment(folder)
            calls = []
            def run_session(command, ssh, *, env):
                calls.append((command, ssh, env.copy()))
                return 0
            fake_relay = SimpleNamespace(make_ssh_command=lambda *a: ['ssh', *a], run_session=run_session)
            fake_spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
            with patch.object(station, 'ROOT', Path(folder)), \
                 patch.object(station, 'make_environment', return_value=env), \
                 patch.object(station.shutil, 'which', return_value='/usr/bin/ssh'), \
                 patch.object(station, 'compose_prefix', return_value=['docker', 'compose']) as prefix, \
                 patch.object(station.importlib.util, 'spec_from_file_location', return_value=fake_spec), \
                 patch.object(station.importlib.util, 'module_from_spec', return_value=fake_relay), \
                 patch.object(station.subprocess, 'run') as cleanup:
                code = station.main(['calibrate', '--output', 'tmp/new session', '--serial', 'camera-456',
                                     '--remote-reader', '/tmp/reader with space'])
            self.assertEqual(code, 0)
            prefix.assert_called_once_with(env, gui=True, camera_only=True)
            command, ssh, _ = calls[0]
            self.assertIn('-T', command)
            self.assertIn('-i', command)
            self.assertIn('runtime', command)
            self.assertNotIn('control', command)
            self.assertNotIn('vision', command)
            self.assertEqual(command[command.index('--robot-source') + 1], 'stdin')
            self.assertEqual(command[command.index('--output') + 1], '/workspace/daniel_ws/tmp/new session')
            self.assertEqual(command[command.index('--serial') + 1], 'camera-456')
            self.assertIn('/tmp/reader with space', ssh)
            self.assertFalse((Path(folder) / 'tmp/new session').exists())
            cleanup.assert_called_once()
            self.assertEqual(cleanup.call_args.args[0][:3], ['docker', 'rm', '-f'])

    def test_existing_or_outside_output_fails_before_devices_or_connections(self):
        with tempfile.TemporaryDirectory() as folder:
            env = self.environment(folder)
            (Path(folder) / 'existing').mkdir()
            for output in ('existing', '/outside-the-workspace/calibration'):
                with self.subTest(output=output), patch.object(station, 'ROOT', Path(folder)), \
                     patch.object(station, 'make_environment', return_value=env), \
                     patch.object(station.shutil, 'which', return_value='/usr/bin/ssh'), \
                     patch.object(station, 'compose_prefix') as launch, \
                     patch('sys.stderr', io.StringIO()):
                    self.assertEqual(station.main(['calibrate', '--output', output]), 2)
                launch.assert_not_called()

    def test_usb_serial_is_never_automatically_used_as_sdk_serial(self):
        cases = [([], 'camera-123', None),
                 (['--serial', 'optical-456'], 'camera-123', 'optical-456'),
                 (['--usb-serial', 'usb-789'], 'usb-789', None),
                 (['--usb-serial', 'usb-789', '--serial', 'optical-456'], 'usb-789', 'optical-456')]
        for options, usb_serial, sdk_serial in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                env = self.environment(folder)
                calls = []
                fake_relay = SimpleNamespace(make_ssh_command=lambda *a: ['ssh', *a],
                    run_session=lambda command, ssh, **kw: calls.append(command) or 0)
                fake_spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
                with patch.object(station, 'ROOT', Path(folder)), \
                     patch.object(station, 'make_environment', return_value=env), \
                     patch.object(station.shutil, 'which', return_value='/usr/bin/ssh'), \
                     patch.object(station, 'compose_prefix', return_value=['docker', 'compose']), \
                     patch.object(station.importlib.util, 'spec_from_file_location', return_value=fake_spec), \
                     patch.object(station.importlib.util, 'module_from_spec', return_value=fake_relay), \
                     patch.object(station.subprocess, 'run'), patch('sys.stdout', io.StringIO()):
                    self.assertEqual(station.main(['calibrate', *options]), 0)
                self.assertEqual(env['DANIEL_D405_SERIAL'], usb_serial)
                if sdk_serial is None:
                    self.assertNotIn('--serial', calls[0])
                else:
                    self.assertEqual(calls[0][calls[0].index('--serial') + 1], sdk_serial)
                self.assertNotIn(usb_serial, calls[0])

    def test_solve_only_needs_no_ssh_camera_gui_or_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder) / 'saved'
            session.mkdir()
            (session / 'session.json').write_text('{}')
            env = self.environment(folder)
            with patch.object(station, 'ROOT', Path(folder)), \
                 patch.object(station, 'make_environment', return_value=env), \
                 patch.object(station.shutil, 'which') as ssh, \
                 patch.object(station, 'compose_prefix', return_value=['docker', 'compose']) as prefix, \
                 patch.object(station.subprocess, 'call', return_value=0) as launch:
                self.assertEqual(station.main(['calibrate', '--solve-only', 'saved']), 0)
            ssh.assert_not_called()
            prefix.assert_called_once_with(env)
            command = launch.call_args.args[0]
            self.assertEqual(command[-2:], ['--session', '/workspace/daniel_ws/saved'])
            self.assertIn('/workspace/daniel_ws/camera_calibration/solve_provisional_session.py', command)


if __name__ == '__main__':
    unittest.main()
