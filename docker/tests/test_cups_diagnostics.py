import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    'cups_diagnostics', Path(__file__).resolve().parents[1] / 'cups_diagnostics.py')
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


def collect_fixture(home, phase, baseline=None):
    """Run the remote reader locally against a temporary HOME, never via SSH."""
    result = subprocess.run([sys.executable, '-c', diagnostics.REMOTE_SOURCE],
                            input=json.dumps({'phase': phase, 'baseline': baseline}),
                            capture_output=True, text=True, timeout=5,
                            env=dict(os.environ, HOME=str(home)))
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


class RemoteEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)
        self.logs = self.home / '.ros/log'
        self.logs.mkdir(parents=True)
        self.log = self.logs / 'ros2_control_node_123_100.log'
        self.log.write_text('[INFO] before run\n')

    def test_append_is_bound_to_original_identity_and_marks_prior_context(self):
        baseline = collect_fixture(self.home, 'baseline')
        self.assertNotIn('text', baseline['logs'][0])
        with self.log.open('a') as stream:
            stream.write('[ERROR] Ruckig error result=-111\n')
        evidence = collect_fixture(self.home, 'failure', baseline)
        item = evidence['logs'][0]
        self.assertEqual(item['origin'], 'baseline_log')
        self.assertEqual(item['baseline_offset'], len('[INFO] before run\n'))
        self.assertTrue(item['includes_pre_session_context'])
        self.assertIn('result=-111', item['text'])
        self.assertEqual(item['appended_text'], '[ERROR] Ruckig error result=-111\n')
        self.assertFalse(item['shrunk_since_baseline'])

    def test_replacement_is_not_attributed_to_old_inode(self):
        baseline = collect_fixture(self.home, 'baseline')
        self.log.rename(self.logs / 'saved.log')
        self.log.write_text('[ERROR] replacement\n')
        item = collect_fixture(self.home, 'failure', baseline)['logs'][0]
        self.assertEqual(item['origin'], 'replaced_baseline_log')
        self.assertNotIn('baseline_offset', item)

    def test_original_missing_and_later_log_are_distinguished(self):
        baseline = collect_fixture(self.home, 'baseline')
        self.log.unlink()
        later = self.logs / 'ros2_control_node_456_200.log'
        later.write_text('[ERROR] another process\n')
        evidence = collect_fixture(self.home, 'failure', baseline)
        self.assertEqual(evidence['missing_baseline_logs'], [self.log.name])
        self.assertEqual(evidence['logs'][0]['name'], later.name)
        self.assertEqual(evidence['logs'][0]['origin'], 'other_log_modified_since_baseline')

    def test_no_start_record_is_explicitly_unattributed(self):
        evidence = collect_fixture(self.home, 'failure')
        self.assertEqual(evidence['logs'][0]['origin'], 'unattributed_current_log')
        self.assertIsNone(evidence['process_identities_changed'])

    def test_large_increment_is_bounded_and_reports_truncation(self):
        baseline = collect_fixture(self.home, 'baseline')
        with self.log.open('a') as stream:
            stream.write('x' * 200000 + '\n[ERROR] last error\n')
        item = collect_fixture(self.home, 'failure', baseline)['logs'][0]
        self.assertLessEqual(len(item['text'].encode()), 65536)
        self.assertTrue(item['truncated_since_baseline'])
        self.assertFalse(item['includes_pre_session_context'])
        self.assertTrue(item['text'].endswith('[ERROR] last error\n'))

    def test_unrelated_files_and_symlinks_are_never_read(self):
        secret = self.home / 'secret'
        secret.write_text('PRIVATE_VALUE')
        (self.logs / 'ros2_control_node_789_300.log').symlink_to(secret)
        (self.logs / 'other.log').write_text('PRIVATE_VALUE')
        evidence = collect_fixture(self.home, 'failure')
        self.assertEqual(len(evidence['logs']), 1)
        self.assertNotIn('PRIVATE_VALUE', json.dumps(evidence))

    def test_shrunk_file_is_marked_even_if_inode_is_unchanged(self):
        self.log.write_text('old context' * 100)
        baseline = collect_fixture(self.home, 'baseline')
        self.log.write_text('[ERROR] truncated\n')
        item = collect_fixture(self.home, 'failure', baseline)['logs'][0]
        self.assertTrue(item['shrunk_since_baseline'])

    def test_pre_session_error_and_partial_line_are_not_new_errors(self):
        self.log.write_text('[ERROR] old error\n[ERROR] started before baseline')
        baseline = collect_fixture(self.home, 'baseline')
        with self.log.open('a') as stream:
            stream.write(' and finished after\n[ERROR] new error\n')
        item = collect_fixture(self.home, 'failure', baseline)['logs'][0]
        self.assertEqual(item['appended_text'], '[ERROR] new error\n')
        self.assertIn('old error', item['text'])

    def test_baseline_log_is_retained_even_with_many_new_logs(self):
        baseline = collect_fixture(self.home, 'baseline')
        for i in range(6):
            (self.logs / f'ros2_control_node_{500+i}_later.log').write_text('[INFO] later\n')
        evidence = collect_fixture(self.home, 'failure', baseline)
        self.assertEqual(evidence['logs'][0]['name'], self.log.name)
        self.assertLessEqual(len(evidence['logs']), 4)


class HostCollectionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.session = Path(self.folder.name)
        self.env = {'HOME': str(self.session), 'DANIEL_ROBOT_PC_IP': '192.168.50.1',
                    'OPENAI_API_KEY': 'PRIVATE_VALUE'}
        self.output = io.StringIO()

    def test_no_password_prompt_five_second_bound_and_credentials_not_in_command(self):
        remote = {'status': 'ok', 'logs': [], 'remote_time': 5}
        response = subprocess.CompletedProcess([], 0, json.dumps(remote), '')
        with patch.object(diagnostics.subprocess, 'run', return_value=response) as run:
            result = diagnostics.capture(self.session, self.env, 'baseline')
        self.assertEqual(result['status'], 'ok')
        command = run.call_args.args[0]
        self.assertIn('BatchMode=yes', command)
        self.assertIn('StrictHostKeyChecking=yes', command)
        self.assertIn('ConnectTimeout=3', command)
        self.assertIn('ControlPath=' + str(self.session / '.ssh/franka-stream-%r@%h:%p'), command)
        self.assertEqual(run.call_args.kwargs['timeout'], 5)
        self.assertNotIn('PRIVATE_VALUE', ' '.join(command))
        self.assertNotIn('PRIVATE_VALUE', (self.session / 'm70q-baseline.json').read_text())

    def test_failure_request_reuses_saved_baseline_and_writes_exact_error(self):
        baseline = {'status': 'ok', 'logs': [], 'remote_time': 123}
        (self.session / 'm70q-baseline.json').write_text(json.dumps({'remote': baseline}))
        error = '[ERROR] [123] [cartesian_stream_controller]: Ruckig error: stopping; result=-111'
        remote = {'status': 'ok', 'logs': [{'path': '/home/franka/.ros/log/ros2_control_node_1.log',
                  'origin': 'baseline_log', 'text': error + '\n', 'appended_text': error + '\n'}]}
        response = subprocess.CompletedProcess([], 0, json.dumps(remote), '')
        with patch.object(diagnostics.subprocess, 'run', return_value=response) as run, \
                contextlib.redirect_stdout(self.output):
            record = diagnostics.capture(self.session, self.env, 'failure')
        self.assertEqual(record['status'], 'ok')
        self.assertEqual(json.loads(run.call_args.kwargs['input'])['baseline'], baseline)
        self.assertIn(error, (self.session / 'm70q-controller.log').read_text())
        self.assertIn(error, self.output.getvalue())
        self.assertIn('pre-session context', self.output.getvalue())

    def test_unchanged_old_errors_saved_as_context_but_not_printed_as_current(self):
        error = '[ERROR] from before experiment'
        remote = {'status': 'ok', 'logs': [{'path': '/home/franka/.ros/log/ros2_control_node_1.log',
                  'origin': 'baseline_log', 'text': error + '\n', 'appended_text': ''}]}
        response = subprocess.CompletedProcess([], 0, json.dumps(remote), '')
        with patch.object(diagnostics.subprocess, 'run', return_value=response), \
                contextlib.redirect_stdout(self.output):
            diagnostics.capture(self.session, self.env, 'failure')
        self.assertIn(error, (self.session / 'm70q-controller.log').read_text())
        self.assertNotIn(error, self.output.getvalue())

    def test_ssh_unavailable_timeout_and_bad_response_are_nonfatal_and_recorded(self):
        for response in (OSError('missing ssh'), subprocess.TimeoutExpired('ssh', 5),
                         subprocess.CompletedProcess([], 255, '', 'Permission denied'),
                         subprocess.CompletedProcess([], 0, 'not JSON', ''),
                         subprocess.CompletedProcess([], 0, '{"status":"ok","logs":[{}]}', '')):
            with self.subTest(response=response), contextlib.redirect_stdout(self.output):
                kwargs = {'side_effect': response} if isinstance(response, Exception) else {'return_value': response}
                with patch.object(diagnostics.subprocess, 'run', **kwargs):
                    record = diagnostics.capture(self.session, self.env, 'failure')
                self.assertEqual(record['status'], 'unavailable')
                saved = json.loads((self.session / 'm70q-failure.json').read_text())
                self.assertEqual(saved['status'], 'unavailable')

    def test_unavailable_baseline_does_not_prevent_later_unattributed_collection(self):
        (self.session / 'm70q-baseline.json').write_text('{"status":"unavailable"}')
        response = subprocess.CompletedProcess([], 0, '{"status":"ok","logs":[]}', '')
        with patch.object(diagnostics.subprocess, 'run', return_value=response) as run, \
                contextlib.redirect_stdout(self.output):
            record = diagnostics.capture(self.session, self.env, 'failure')
        self.assertEqual(record['status'], 'ok')
        self.assertIsNone(json.loads(run.call_args.kwargs['input'])['baseline'])


if __name__ == '__main__':
    unittest.main()
