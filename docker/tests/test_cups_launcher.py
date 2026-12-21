import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def module(name):
    path = Path(__file__).resolve().parents[1] / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


station = module('station')
models = module('setup_cups_models')


class Process:
    def __init__(self, runtime=False, fail_worker=False, on_first_wait=None, runtime_result=0):
        self.runtime, self.fail_worker = runtime, fail_worker
        self.waits = 0
        self.on_first_wait = on_first_wait
        self.runtime_result = runtime_result

    def wait(self, timeout=None):
        self.waits += 1
        if self.runtime and self.fail_worker and self.waits == 1:
            if self.on_first_wait is not None:
                self.on_first_wait()
            raise subprocess.TimeoutExpired('runtime', timeout)
        return self.runtime_result if self.runtime else 0

    def poll(self):
        return 7 if self.fail_worker and not self.runtime else None


class CupsLauncherTests(unittest.TestCase):
    def launch(self, root, options=(), *, fail_worker=False, orderly_stop=False, output=None,
               runtime_result=0, capture_hook=None):
        (root / 'calibration.json').write_text('{}')
        (root / '.env.cups').write_text('OPENAI_API_KEY=private-value\n')
        commands, prefixes = [], []
        env = {'DANIEL_CACHE_DIR': str(root / 'cache'), 'OPENAI_API_KEY': 'private-value',
               'MASK_SELECTION_MODEL': 'gpt-6-luna', 'CUPS_MODEL': 'gpt-6-astra'}

        def process(command, **kwargs):
            commands.append(command)
            def stop_marker():
                session = next((root / 'tmp/cups').glob('session-*'))
                (session / 'stop').touch()
            return Process('cups.run' in command, fail_worker,
                           stop_marker if orderly_stop else None, runtime_result)

        def prefix(environment, devices=False, gui=False):
            prefixes.append((devices, gui))
            return ['docker', 'compose']

        with ExitStack() as stack:
            stack.enter_context(patch.object(station, 'ROOT', root))
            stack.enter_context(patch.object(station, 'make_environment', return_value=env))
            stack.enter_context(patch.object(station, 'robot_pc_route', return_value={'source': '192.168.50.2'}))
            stack.enter_context(patch.object(station, 'write_client_profile', return_value='/cache/dds.xml'))
            stack.enter_context(patch.object(station, 'compose_prefix', side_effect=prefix))
            prepare = stack.enter_context(patch.object(station, 'setup_cups'))
            cleanup = stack.enter_context(patch.object(station.subprocess, 'run'))
            stack.enter_context(patch.object(station, 'capture_cups_controller_logs',
                                            side_effect=capture_hook))
            stack.enter_context(patch.object(station.subprocess, 'Popen', side_effect=process))
            stack.enter_context(patch('sys.stdout', output if output is not None else io.StringIO()))
            error = stack.enter_context(patch('sys.stderr', new_callable=io.StringIO))
            result = station.main(['cups', '--calibration', 'calibration.json',
                                   '--api-config', '.env.cups', *options])
        return result, commands, prefixes, prepare, cleanup, error.getvalue()

    def test_preview_owns_only_its_containers_and_keeps_secret_out_of_arguments(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            result, commands, prefixes, prepare, cleanup, _ = self.launch(Path(folder), output=output)
        self.assertEqual(result, 0)
        self.assertEqual(len(commands), 3)
        runtime = commands[-1]
        self.assertNotIn('--live', runtime)
        self.assertIn('cups.run', runtime)
        self.assertIn('/workspace/daniel_ws/calibration.json', runtime)
        self.assertIn('/workspace/daniel_ws/.env.cups', runtime)
        self.assertIn('OPENAI_API_KEY', runtime)
        self.assertIn('MASK_SELECTION_MODEL', runtime)
        self.assertIn('CUPS_MODEL', runtime)
        self.assertEqual(runtime[runtime.index('--stick-speed') + 1], '0.03')
        self.assertIn('joystick target progression=0.03 m/s', output.getvalue())
        for command in commands[:-1]:
            self.assertNotIn('MASK_SELECTION_MODEL', command)
            self.assertNotIn('CUPS_MODEL', command)
            self.assertNotIn('--stick-speed', command)
        self.assertFalse(any('private-value' in word for command in commands for word in command))
        self.assertEqual(prefixes, [(True, True), (False, False)])
        prepare.assert_called_once()
        self.assertFalse(prepare.call_args.kwargs['check'])
        names = [c[c.index('--name') + 1] for c in commands]
        self.assertEqual(len(set(names)), 3)
        stops = [c.args[0][-1] for c in cleanup.call_args_list if c.args[0][1] == 'stop']
        self.assertEqual(stops, list(reversed(names)))

    def test_custom_stick_speed_is_forwarded_only_to_runtime_and_reported(self):
        for speed in ('0.02', '0.14'):
            with self.subTest(speed=speed), tempfile.TemporaryDirectory() as folder:
                output = io.StringIO()
                result, commands, _, _, _, _ = self.launch(
                    Path(folder), ['--live', '--stick-speed', speed], output=output)
                self.assertEqual(result, 0)
                runtime = commands[-1]
                self.assertEqual(runtime[runtime.index('--stick-speed') + 1], speed)
                self.assertIn(f'joystick target progression={speed} m/s', output.getvalue())
                for command in commands[:-1]:
                    self.assertNotIn('--stick-speed', command)

    def test_invalid_stick_speed_stops_before_devices_models_or_workers(self):
        for speed in ('0', '-0.01', 'nan', 'inf', '-inf', '0.140001'):
            with self.subTest(speed=speed), ExitStack() as stack:
                stack.enter_context(patch.object(station, 'make_environment', return_value={}))
                route = stack.enter_context(patch.object(station, 'robot_pc_route'))
                compose = stack.enter_context(patch.object(station, 'compose_prefix'))
                prepare = stack.enter_context(patch.object(station, 'setup_cups'))
                worker = stack.enter_context(patch.object(station.subprocess, 'Popen'))
                error = stack.enter_context(patch('sys.stderr', new_callable=io.StringIO))
                result = station.main(['cups', '--calibration', 'missing.json',
                                       f'--stick-speed={speed}'])
                self.assertEqual(result, 2)
                self.assertIn('--stick-speed must be finite', error.getvalue())
                route.assert_not_called()
                compose.assert_not_called()
                prepare.assert_not_called()
                worker.assert_not_called()

    def test_check_does_not_download_models_or_require_gui(self):
        with tempfile.TemporaryDirectory() as folder:
            result, commands, prefixes, prepare, _, _ = self.launch(Path(folder), ['--check'])
        self.assertEqual(result, 0)
        self.assertIn('--check', commands[-1])
        self.assertNotIn('--live', commands[-1])
        self.assertEqual(prefixes[0], (True, False))
        self.assertTrue(prepare.call_args.kwargs['check'])

    def test_planner_task_and_speed_are_forwarded_without_changing_worker_commands(self):
        task = '抓取黑色管子并将其插入杯子'
        for options, speed in ((['--task', task], '0.03'),
                               (['--insert', '--insertion-speed', '0.01'], '0.01')):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                result, commands, _, _, _, _ = self.launch(Path(folder), options)
                self.assertEqual(result, 0)
                runtime = commands[-1]
                self.assertIn('--insert', runtime)
                self.assertEqual(runtime[runtime.index('--insertion-speed')+1], speed)
                if '--task' in options:
                    self.assertEqual(runtime[runtime.index('--task')+1], task)
                self.assertNotIn('--live', runtime)
                for command in commands[:-1]:
                    self.assertNotIn('--task', command)
                    self.assertNotIn('--insert', command)

    def test_optional_geometry_stays_inside_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'geometry.json').write_text('{}')
            result, commands, _, _, _, _ = self.launch(root, [
                '--insert', '--insertion-geometry', 'geometry.json'])
            self.assertEqual(result, 0)
            self.assertIn('/workspace/daniel_ws/geometry.json', commands[-1])
        for options in (['--insert', '--insertion-geometry', '/etc/passwd'],
                        ['--insertion-geometry', 'geometry.json'],
                        ['--insert', '--insertion-geometry', 'missing.json']):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                result, commands, _, prepare, _, _ = self.launch(Path(folder), options)
                self.assertEqual(result, 2)
                self.assertFalse(commands)
                prepare.assert_not_called()

    def test_invalid_insertion_speed_is_rejected_before_models_or_workers(self):
        for speed in ('0', '-0.01', 'nan', 'inf', '0.140001'):
            with self.subTest(speed=speed), tempfile.TemporaryDirectory() as folder:
                result, commands, _, prepare, _, error = self.launch(Path(folder), [
                    '--insert', f'--insertion-speed={speed}'])
                self.assertEqual(result, 2)
                self.assertIn('--insertion-speed', error)
                self.assertFalse(commands)
                prepare.assert_not_called()

    def test_nonfinite_keypoint_height_is_rejected_before_models_or_workers(self):
        for height in ('nan', 'inf', '-inf'):
            with self.subTest(height=height), tempfile.TemporaryDirectory() as folder:
                result, commands, _, prepare, _, error = self.launch(Path(folder), [
                    f'--keypoint-min-z={height}'])
                self.assertEqual(result, 2)
                self.assertIn('--keypoint-min-z', error)
                self.assertFalse(commands)
                prepare.assert_not_called()

    def test_explicit_live_flag_is_passed_only_to_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            result, commands, _, _, _, _ = self.launch(Path(folder), [
                '--live', '--headless', '--bounds-min', '0.1', '-0.5', '0.05',
                '--bounds-max', '0.7', '0.5', '0.8', '--keypoint-min-z', '-0.025'])
        self.assertEqual(result, 0)
        self.assertIn('--keypoint-min-z=-0.025', commands[-1])
        self.assertIn('--live', commands[-1])
        self.assertIn('--headless', commands[-1])
        i = commands[-1].index('--bounds-min')
        self.assertEqual(commands[-1][i + 1:i + 4], ['0.1', '-0.5', '0.05'])
        for command in commands[:-1]:
            self.assertNotIn('--live', command)
            self.assertNotIn('OPENAI_API_KEY', command)

    def test_worker_failure_stops_runtime_and_preserves_log_location(self):
        with tempfile.TemporaryDirectory() as folder:
            result, commands, _, _, cleanup, error = self.launch(Path(folder), fail_worker=True)
            self.assertTrue(list((Path(folder) / 'tmp/cups').glob('session-*/vision.container.log')))
        self.assertEqual(result, 2)
        self.assertIn('vision worker exited', error)
        self.assertEqual(sum(c.args[0][1] == 'stop' for c in cleanup.call_args_list), 3)

    def test_worker_exit_during_orderly_runtime_shutdown_is_not_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            result, _, _, _, cleanup, error = self.launch(
                Path(folder), fail_worker=True, orderly_stop=True)
        self.assertEqual(result, 0)
        self.assertNotIn('worker exited', error)
        self.assertEqual(sum(c.args[0][1] == 'stop' for c in cleanup.call_args_list), 3)

    def test_external_calibration_is_rejected_before_model_or_robot_access(self):
        args = argparse.Namespace(calibration='/etc/passwd', api_config=None, live=False, check=False, headless=True)
        with patch.object(station, 'robot_pc_route') as route, patch.object(station, 'setup_cups') as prepare:
            with self.assertRaises(ValueError):
                station.run_cups(args, {})
        route.assert_not_called()
        prepare.assert_not_called()

    def test_check_and_live_are_mutually_exclusive(self):
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as result:
            station.main(['cups', '--calibration', 'x.json', '--live', '--check'])
        self.assertEqual(result.exception.code, 2)

    def test_live_failure_collects_after_all_container_cleanup(self):
        phases = []
        with tempfile.TemporaryDirectory() as folder:
            def collect(session, env, phase):
                phases.append(phase)
                if phase == 'baseline':
                    self.assertFalse(list(session.glob('*.container.log')))
                else:
                    # Popen is mocked; the launcher must already have requested
                    # every stop and removal before the blocking SSH collector.
                    calls = station.subprocess.run.call_args_list
                    self.assertEqual(sum(c.args[0][1] == 'stop' for c in calls), 3)
                    self.assertEqual(sum(c.args[0][1] == 'rm' for c in calls), 3)
            result, _, _, _, _, _ = self.launch(
                Path(folder), ['--live'], runtime_result=1, capture_hook=collect)
        self.assertEqual(result, 1)
        self.assertEqual(phases, ['baseline', 'failure'])

    def test_success_live_collects_baseline_only_and_preview_check_never_ssh(self):
        for options, expected in ((['--live'], ['baseline']), ([], []), (['--check'], [])):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                phases = []
                result, _, _, _, _, _ = self.launch(
                    Path(folder), options,
                    capture_hook=lambda session, env, phase: phases.append(phase))
                self.assertEqual(result, 0)
                self.assertEqual(phases, expected)


class ModelAssetTests(unittest.TestCase):
    def test_check_hash_mismatch_does_not_download_or_replace_file(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'weights.pth'
            file.write_bytes(b'wrong')
            entry = dict(url='https://example.invalid/weights', sha256=hashlib.sha256(b'right').hexdigest())
            with patch.object(models.urllib.request, 'urlopen') as download, self.assertRaisesRegex(ValueError, 'unverified'):
                models.verified_download(entry, file, check=True)
            download.assert_not_called()
            self.assertEqual(file.read_bytes(), b'wrong')

    def test_verified_local_fixture_replaces_only_after_hash_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            source.write_bytes(b'fixture-weights')
            target = Path(folder) / 'models/weights.pth'
            entry = dict(url=source.as_uri(), sha256=models.digest(source))
            models.verified_download(entry, target)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            with patch.object(models.urllib.request, 'urlopen') as download:
                models.verified_download(entry, target)
            download.assert_not_called()

    def test_manifest_keeps_original_model_and_source_identities(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / 'cups-models.json').read_text())
        self.assertEqual(len(manifest['sources']), 4)
        models_by_name = {entry['name']: entry for entry in manifest['models']}
        self.assertEqual(models_by_name['checkpoint-rs.tar']['sha256'],
                         '60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868')
        self.assertIn('dinov2_vits14_reg4_pretrain.pth', models_by_name)
        self.assertEqual({len(entry['sha256']) for entry in manifest['sources'] + manifest['models']}, {64})


if __name__ == '__main__':
    unittest.main()
