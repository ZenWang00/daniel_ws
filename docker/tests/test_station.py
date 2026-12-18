import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('daniel_station', Path(__file__).resolve().parents[1] / 'station.py')
station = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(station)


class StationTests(unittest.TestCase):
    def test_client_refuses_lab_gateway_before_container_or_cache_write(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / 'cache'
            env = {'DANIEL_CACHE_DIR': str(cache), 'DANIEL_ROBOT_PC_IP': '192.168.50.1'}
            route = [{'dst': '192.168.50.1', 'gateway': '10.11.42.1',
                      'dev': 'enx0c3796c62174', 'prefsrc': '10.11.42.129'}]
            error = io.StringIO()
            with patch.object(station, 'make_environment', return_value=env), \
                 patch.object(station, 'query', return_value=(0, json.dumps(route))), \
                 patch.object(station.subprocess, 'call') as launch, patch('sys.stderr', error):
                self.assertEqual(station.main(['client', 'python', 'franka_stream/franka_client.py', 'pose']), 2)
            launch.assert_not_called()
            self.assertFalse(cache.exists())
            self.assertIn('gateway=10.11.42.1', error.getvalue())

    def test_client_route_rejects_invalid_or_local_routes(self):
        for reply in ('not JSON', '[]', '{}', '[null]',
                      '[{"dev":"eth0"}]',
                      '[{"dev":"eth0","prefsrc":"192.168.50.2","flags":["linkdown"]}]',
                      '[{"dev":"lo","type":"local","prefsrc":"192.168.50.1"}]'):
            with self.subTest(reply=reply), \
                 patch.object(station, 'query', return_value=(0, reply)), self.assertRaises(ValueError):
                station.robot_pc_route({'DANIEL_ROBOT_PC_IP': '192.168.50.1'})
        with patch.object(station, 'query', return_value=(2, 'Network is unreachable')), \
             self.assertRaisesRegex(ValueError, 'Network is unreachable'):
            station.robot_pc_route({'DANIEL_ROBOT_PC_IP': '192.168.50.1'})

    def test_client_uses_cache_mount_and_literal_payload_without_local_control(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {'DANIEL_CACHE_DIR': folder, 'DANIEL_ROBOT_PC_IP': '192.168.50.1',
                   'ROS_DOMAIN_ID': '77'}
            route = [{'dst': '192.168.50.1', 'dev': 'enx6c1ff771faf0', 'prefsrc': '192.168.50.2'}]
            payload = ['python', '-c', 'print("$HOME")']
            with patch.object(station, 'make_environment', return_value=env), \
                 patch.object(station, 'query', return_value=(0, json.dumps(route))), \
                 patch.object(station, 'doctor') as doctor, \
                 patch.object(station.subprocess, 'call', return_value=0) as launch:
                self.assertEqual(station.main(['client', '--', *payload]), 0)
            doctor.assert_not_called()
            argv = launch.call_args.args[0]
            self.assertEqual(argv[-4:], ['runtime', *payload])
            self.assertNotIn('control', argv)
            mounted_file = next(a.partition('=')[2] for a in argv if a.startswith('FASTRTPS_DEFAULT_PROFILES_FILE='))
            relative = Path(mounted_file).relative_to('/home/daniel/.cache')
            profile = ET.parse(Path(folder) / relative)
            ns = {'dds': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
            self.assertEqual(profile.findtext('.//dds:interfaceWhiteList/dds:address', namespaces=ns), '192.168.50.2')
            self.assertEqual(profile.findtext('.//dds:useBuiltinTransports', namespaces=ns), 'false')
            self.assertEqual(profile.find('dds:participant', ns).get('is_default_profile'), 'true')
            self.assertEqual(len(list((Path(folder) / 'franka_stream').iterdir())), 1)

    def test_client_doctor_checks_route_without_realtime_or_peer_contact(self):
        route = [{'dst': '192.168.50.1', 'dev': 'enx6c1ff771faf0', 'prefsrc': '192.168.50.2'}]
        def fake_query(argv, env=None):
            if argv[:3] == ['docker', 'compose', 'version']:
                return 0, '5.5.0'
            if argv[:2] == ['docker', 'info']:
                return 0, '{"OSType":"linux"}'
            if argv[:3] == ['docker', 'context', 'inspect']:
                return 0, '"unix:///var/run/docker.sock"'
            if argv == ['ip', '-j', '-4', 'route', 'get', '192.168.50.1']:
                return 0, json.dumps(route)
            raise AssertionError(f'Unexpected external command: {argv}')
        with patch.object(station, 'query', side_effect=fake_query), \
             patch.object(station.platform, 'system', return_value='Linux'), \
             patch.object(station.platform, 'machine', return_value='x86_64'), \
             patch.object(station, 'discover_d405', return_value=[]):
            report = station.doctor({'DANIEL_ROBOT_PC_IP': '192.168.50.1', 'DANIEL_WORKER_CPUS': '0,1'}, 'client')
        self.assertTrue(report['passed'])
        checks = {c['name']: c for c in report['checks']}
        self.assertNotIn('preempt_rt', checks)
        self.assertNotIn('realtime_cpus', checks)
        self.assertNotIn('robot_version_record', checks)
        self.assertFalse(checks['peer_not_tested']['required'])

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

    def test_devices_map_selected_host_gamepad_with_its_group(self):
        env = {'DANIEL_XBOX_DEVICE': 'auto'}
        pads = [dict(device='/dev/input/js0', name='Keyboard', compatible=False, detail='Missing axes'),
                dict(device='/dev/input/js1', name='Xbox', compatible=True, detail='Required axes/LB')]
        def device_stat(path):
            groups = {'/dev/bus/usb/002/006': 46, '/dev/input/js1': 109}
            return SimpleNamespace(st_mode=stat.S_IFCHR | 0o660, st_gid=groups[str(path)])
        with patch.object(station, 'discover_d405', return_value=[{'device': '/dev/bus/usb/002/006'}]), \
             patch.object(station, 'discover_gamepads', return_value=pads), \
             patch.object(Path, 'exists', return_value=True), \
             patch.object(Path, 'stat', device_stat), patch('sys.stderr', io.StringIO()):
            command = station.compose_prefix(env, devices=True)
        self.assertIn(str(station.HERE / 'compose.devices.yaml'), command)
        self.assertEqual(env['DANIEL_XBOX_DEVICE'], '/dev/input/js1')
        self.assertEqual(env['DANIEL_INPUT_GID'], '109')
        self.assertEqual(env['DANIEL_USB_GID'], '46')

    def test_old_keyboard_setting_refuses_before_container_launch(self):
        pads = [dict(device='/dev/input/js0', name='Keyboard', compatible=False, detail='Missing axes'),
                dict(device='/dev/input/js1', name='Xbox', compatible=True, detail='Required axes/LB')]
        error = io.StringIO()
        with patch.object(station, 'make_environment', return_value={'DANIEL_XBOX_DEVICE': '/dev/input/js0'}), \
             patch.object(station, 'discover_d405', return_value=[{'device': '/dev/bus/usb/002/006'}]), \
             patch.object(station, 'discover_gamepads', return_value=pads), \
             patch.object(station.subprocess, 'call') as launch, patch('sys.stderr', error):
            self.assertEqual(station.main(['run', '--devices', 'runtime', 'python',
                                           'franka_stream/xbox_teleop.py']), 2)
        launch.assert_not_called()
        self.assertIn('DANIEL_XBOX_DEVICE=auto', error.getvalue())
        self.assertIn('/dev/input/js1', error.getvalue())

    def test_gamepad_listing_does_not_load_config_or_start_docker(self):
        pads = [dict(device='/dev/input/js1', name='Xbox', compatible=True, detail='Required axes/LB')]
        output = io.StringIO()
        with patch.object(station, 'discover_gamepads', return_value=pads), \
             patch.object(station, 'read_config') as config, \
             patch.object(station.subprocess, 'call') as launch, patch('sys.stdout', output):
            self.assertEqual(station.main(['gamepads']), 0)
        config.assert_not_called()
        launch.assert_not_called()
        self.assertIn('MATCH /dev/input/js1: Xbox', output.getvalue())

    def test_gamepad_environment_overrides_old_config_without_changing_it(self):
        config = {'DANIEL_XBOX_DEVICE': '/dev/input/js0'}
        with patch.dict(os.environ, {'DANIEL_XBOX_DEVICE': 'auto'}, clear=True):
            env = station.make_environment(config)
        self.assertEqual(env['DANIEL_XBOX_DEVICE'], 'auto')
        self.assertEqual(config['DANIEL_XBOX_DEVICE'], '/dev/input/js0')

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
            self.assertEqual(launch.call_args.args[0][-5:], ['build', 'runtime', 'vision', 'offline', 'grasp'])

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
