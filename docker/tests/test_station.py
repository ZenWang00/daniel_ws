import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('daniel_station', Path(__file__).resolve().parents[1] / 'station.py')
station = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(station)


class StationTests(unittest.TestCase):
    def test_workers_exclude_realtime_cores(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(os, 'sched_getaffinity', return_value={0, 1, 2, 3}):
            env = station.make_environment({'DANIEL_RT_CPUS': '0-1'})
        self.assertEqual(env['DANIEL_WORKER_CPUS'], '2,3')
        self.assertEqual(Path(env['DANIEL_WORKSPACE']), Path(__file__).resolve().parents[2])

    def test_rejects_overlapping_or_missing_cores(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(os, 'sched_getaffinity', return_value={0, 1, 2, 3}):
            for settings in ({'DANIEL_RT_CPUS': '0', 'DANIEL_WORKER_CPUS': '0,1'},
                             {'DANIEL_RT_CPUS': '4'}, {'DANIEL_RT_CPUS': '0-3'}):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    station.make_environment(settings)

    def test_config_is_data_not_shell(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / '.env'
            marker = Path(folder) / 'not-created'
            value = f'$(touch {marker})'
            file.write_text('ROBOT_IP=' + value + '\n')
            self.assertEqual(station.read_config(file)['ROBOT_IP'], value)
            self.assertFalse(marker.exists())
            file.write_text('HOME=/unexpected\n')
            with self.assertRaises(ValueError):
                station.read_config(file)

    def test_external_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            station.container_path('/etc/passwd')
        self.assertEqual(station.container_path('tmp/capture.json'),
                         '/workspace/daniel_ws/tmp/capture.json')

    def test_d405_selected_by_serial_and_actual_bus(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, serial in enumerate(('one', 'two')):
                device = root / f'1-{i}'
                device.mkdir()
                for name, value in dict(product='Intel(R) RealSense(TM) Depth Camera 405', serial=serial,
                                        idVendor='8086', idProduct='0b5b',
                                        busnum='2', devnum=str(i + 5)).items():
                    (device / name).write_text(value)
            found = station.discover_d405('two', root)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]['device'], '/dev/bus/usb/002/006')

    def test_control_refuses_before_any_container_launch(self):
        with patch.object(station, 'make_environment', return_value={}), \
             patch.object(station, 'doctor', return_value={'passed': False, 'checks': []}), \
             patch.object(station.subprocess, 'call') as launch:
            self.assertEqual(station.main(['control', '--controllers-yaml', 'tmp/absent.yaml']), 2)
            launch.assert_not_called()

    def test_run_passes_literal_argv_and_no_devices_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {'DANIEL_CACHE_DIR': folder}
            with patch.object(station, 'make_environment', return_value=env), \
                 patch.object(station.subprocess, 'call', return_value=0) as launch:
                self.assertEqual(station.main(['run', 'offline', 'python', '-c', 'print("$HOME")']), 0)
            argv = launch.call_args.args[0]
            root = Path(__file__).resolve().parents[2]
            self.assertEqual(argv[argv.index('--project-directory') + 1], str(root))
            self.assertEqual(argv[argv.index('-f') + 1], str(root / 'compose.yaml'))
            self.assertEqual(argv[-5:], ['--no-deps', 'offline', 'python', '-c', 'print("$HOME")'])
            self.assertNotIn(str(station.HERE / 'compose.devices.yaml'), argv)

    def test_build_without_services_builds_all_supported_environments(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(station, 'make_environment', return_value={'DANIEL_CACHE_DIR': folder}), \
                 patch.object(station.subprocess, 'call', return_value=0) as launch:
                self.assertEqual(station.main(['build']), 0)
            self.assertEqual(launch.call_args.args[0][-4:], ['build', 'runtime', 'vision', 'offline'])

    def test_build_reports_downloaded_txt_filename_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'docker').mkdir()
            (root / 'compose.yaml').write_text('services: {}\n')
            (root / 'docker/Dockerfile.runtime.txt').write_text('FROM scratch\n')
            error = io.StringIO()
            with patch.object(station, 'ROOT', root), \
                 patch.object(station, 'make_environment') as environment, \
                 patch.object(station.subprocess, 'call') as launch, \
                 patch('sys.stderr', error):
                self.assertEqual(station.main(['build', 'runtime']), 2)
            environment.assert_not_called()
            launch.assert_not_called()
            self.assertIn('docker/Dockerfile.runtime', error.getvalue())
            self.assertIn('.txt suffix found', error.getvalue())

    def test_build_reports_all_missing_sources_and_nested_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'docker').mkdir()
            (root / 'compose.yaml').write_text('services: {}\n')
            (root / 'docker/Dockerfile.runtime').write_text(
                'FROM scratch\nCOPY camera_calibration/robot_state_reader.cpp /reader.cpp\n'
                'COPY franka_stream/franka_stream/ /franka_stream/\n')
            nested = root / 'daniel_ws/camera_calibration'
            nested.mkdir(parents=True)
            (nested / 'robot_state_reader.cpp').write_text('// reader\n')
            cache = root / 'cache'
            error = io.StringIO()
            with patch.object(station, 'ROOT', root), \
                 patch.object(station, 'make_environment', return_value={'DANIEL_CACHE_DIR': str(cache)}), \
                 patch.object(station.subprocess, 'call') as launch, \
                 patch('sys.stderr', error):
                self.assertEqual(station.main(['build', 'runtime']), 2)
            launch.assert_not_called()
            self.assertFalse(cache.exists())
            self.assertIn('camera_calibration/robot_state_reader.cpp', error.getvalue())
            self.assertIn('franka_stream/franka_stream/', error.getvalue())
            self.assertIn('one level too deep', error.getvalue())
            self.assertIn('complete repository', error.getvalue())

    def test_build_only_checks_selected_service_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'docker').mkdir()
            (root / 'compose.yaml').write_text('services: {}\n')
            (root / 'docker/Dockerfile.vision').write_text(
                'FROM scratch\nCOPY docker/requirements-vision.txt /requirements.txt\n')
            (root / 'docker/requirements-vision.txt').write_text('numpy\n')
            cache = root / 'cache'
            with patch.object(station, 'ROOT', root), \
                 patch.object(station, 'make_environment', return_value={'DANIEL_CACHE_DIR': str(cache)}), \
                 patch.object(station.subprocess, 'call', return_value=0) as launch:
                self.assertEqual(station.main(['build', 'vision']), 0)
            self.assertEqual(launch.call_args.args[0][-2:], ['build', 'vision'])
            self.assertTrue(cache.is_dir())


if __name__ == '__main__':
    unittest.main()
