import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location('calibration_relay', Path(__file__).resolve().parents[1] / 'calibration_relay.py')
relay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relay)


class EventBufferTests(unittest.TestCase):
    def test_backpressure_drops_stale_packets_and_resets_before_next_state(self):
        now = [10.]
        buffer = relay.EventBuffer(clock=lambda: now[0])
        buffer.connection('connecting', 'connect', new_epoch=True)
        buffer.state({'time_ms': 1}, 10.)
        epoch = buffer.epoch
        read_fd, write_fd = os.pipe()
        try:
            os.set_blocking(write_fd, False)
            while True:
                try:
                    os.write(write_fd, b'x' * 4096)
                except BlockingIOError:
                    break
            buffer.flush(write_fd)
            self.assertTrue(buffer.events)
            now[0] = 10.5
            buffer.state({'time_ms': 2}, now[0])
            self.assertGreater(buffer.epoch, epoch)
            self.assertEqual([e['type'] for e in buffer.events], ['connection', 'state'])
            self.assertEqual(buffer.events[0]['state'], 'connected')
            self.assertEqual(buffer.events[-1]['payload']['time_ms'], 2)
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_queue_is_bounded_and_emits_complete_json_lines(self):
        buffer = relay.EventBuffer(clock=lambda: 10., max_events=4)
        buffer.connection('connecting', 'connect', new_epoch=True)
        for i in range(30):
            buffer.state({'time_ms': i}, 10.)
            self.assertLessEqual(len(buffer.events), 4)
        read_fd, write_fd = os.pipe()
        try:
            buffer.flush(write_fd)
            os.close(write_fd)
            write_fd = None
            lines = os.read(read_fd, 16384).decode().splitlines()
            events = [json.loads(line) for line in lines]
            self.assertEqual(events[0]['type'], 'connection')
            self.assertEqual(events[-1]['payload']['time_ms'], 29)
            self.assertEqual(len({e['epoch'] for e in events}), 1)
        finally:
            os.close(read_fd)
            if write_fd is not None:
                os.close(write_fd)

    def test_new_connection_cannot_retain_previous_epoch_packets(self):
        buffer = relay.EventBuffer(clock=lambda: 10.)
        buffer.state({'time_ms': 1}, 10.)
        buffer.connection('disconnected', 'FCI off', new_epoch=True)
        self.assertEqual(len(buffer.events), 1)
        self.assertEqual(buffer.events[0]['state'], 'disconnected')
        buffer.connection('connecting', 'retry', new_epoch=True)
        buffer.state({'time_ms': 0}, 10.)
        self.assertEqual([e.get('state') for e in buffer.events], ['connecting', 'connected', None])

    def test_even_supplementary_unicode_diagnostics_fit_atomic_packets(self):
        buffer = relay.EventBuffer()
        buffer.connection('error', '\U0001f4f7' * 1000, new_epoch=True)
        self.assertLessEqual(len(buffer.encode(buffer.events[0])), relay.MAX_PACKET_BYTES)


class RelayIntegrationTests(unittest.TestCase):
    def run_fake_session(self, source_code, sink_code, **options):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / 'events.jsonl'
            sink = [sys.executable, '-u', '-c', sink_code, str(output)]
            reader = [sys.executable, '-u', '-c', source_code]
            with patch.object(relay, 'stop_process', wraps=relay.stop_process) as stop:
                code = relay.run_session(sink, reader, retry_delay=.02, **options)
            processes = [call.args[0] for call in stop.call_args_list if call.args[0] is not None]
            self.assertTrue(processes)
            self.assertTrue(all(p.poll() is not None for p in processes))
            return code, [json.loads(line) for line in output.read_text().splitlines()]

    def test_finite_readers_reconnect_and_all_processes_are_reaped(self):
        source = "import json,time; print(json.dumps({'time_ms': 0, 'O_T_EE': []}),flush=True); time.sleep(.08)"
        sink = """import json,sys
with open(sys.argv[1], 'w') as f:
    count=0
    for line in sys.stdin:
        f.write(line); f.flush()
        if json.loads(line)['type']=='state':
            count+=1
            if count==3: break
"""
        code, events = self.run_fake_session(source, sink)
        self.assertEqual(code, 0)
        states = [e for e in events if e['type'] == 'state']
        self.assertEqual(len(states), 3)
        self.assertEqual(len({e['epoch'] for e in states}), 3)
        for e in states:
            before = events[:events.index(e)]
            self.assertTrue(any(x['type'] == 'connection' and x['state'] == 'connected' and x['epoch'] == e['epoch'] for x in before))

    def test_stalled_reader_is_terminated_and_reconnected(self):
        source = "import json,time; print(json.dumps({'time_ms': 1}),flush=True); time.sleep(30)"
        sink = """import json,sys
with open(sys.argv[1], 'w') as f:
    for line in sys.stdin:
        f.write(line); f.flush()
        e=json.loads(line)
        if e['type']=='connection' and 'timeout' in e['message']: break
"""
        code, events = self.run_fake_session(source, sink, idle_timeout=.05)
        self.assertEqual(code, 0)
        self.assertTrue(any('timeout' in e.get('message', '') for e in events))

    def test_fatal_setup_error_is_visible_without_restarting_reader(self):
        source = "import sys; print('Calibration reader missing or not executable',file=sys.stderr); sys.exit(127)"
        sink = """import json,sys
with open(sys.argv[1], 'w') as f:
    for line in sys.stdin:
        f.write(line); f.flush()
        if json.loads(line).get('state')=='error': break
"""
        code, events = self.run_fake_session(source, sink)
        self.assertEqual(code, 2)
        self.assertEqual(sum(e.get('state') == 'connecting' for e in events), 1)
        self.assertTrue(any(e.get('state') == 'error' for e in events))

    def test_fci_refusal_retries_and_reports_success_when_state_returns(self):
        # Match the actual libfranka error rather than substituting clean EOF.
        message = ('Read-only robot state stream failed: libfranka: Connection to FCI refused. '
                   'Please install FCI feature or enable FCI mode in Desk.')
        self.assertFalse(relay.fatal_reader_error(1, message))
        with tempfile.TemporaryDirectory() as folder:
            count = Path(folder) / 'attempts'
            source = f'''import json,pathlib,sys,time
p=pathlib.Path({str(count)!r})
n=int(p.read_text())+1 if p.exists() else 1
p.write_text(str(n))
if n < 3:
    print({message!r},file=sys.stderr)
    raise SystemExit(1)
print(json.dumps({{'time_ms': 0}}),flush=True)
time.sleep(.05)
'''
            sink = '''import json,sys
with open(sys.argv[1], 'w') as f:
    for line in sys.stdin:
        f.write(line); f.flush()
        if json.loads(line)['type']=='state': break
'''
            output = io.StringIO()
            with patch('sys.stdout', output), patch('sys.stderr', io.StringIO()):
                code, events = self.run_fake_session(source, sink)
            self.assertEqual(code, 0)
            self.assertEqual(count.read_text(), '3')
            self.assertEqual(sum(e.get('state') == 'connecting' for e in events), 3)
            self.assertFalse(any(e.get('state') == 'error' for e in events))
            self.assertEqual(sum(e['type'] == 'state' for e in events), 1)
            self.assertIn('Robot state stream connected', output.getvalue())


class RemoteCommandTests(unittest.TestCase):
    def test_remote_command_quotes_arguments_and_bounds_lifetime(self):
        command = relay.make_ssh_command('franka@example', '/tmp/reader with spaces', '172.16.0.2', '/tmp/control', 3)
        self.assertEqual(command[-2], 'franka@example')
        remote = shlex.split(command[-1])
        self.assertEqual(remote[:4], ['exec', 'bash', '-c', remote[3]])
        self.assertEqual(remote[-5:], ['/tmp/reader with spaces', '172.16.0.2', '3', '6s', remote[-1]])
        self.assertIn('flock -n -E 75', remote[3])
        self.assertIn('setsid timeout', remote[3])
        for host, reader, ip in [('-oBad', '/tmp/reader', 'ip'), ('host', 'relative', 'ip'), ('host', '/tmp/reader', '-option')]:
            with self.assertRaises(ValueError):
                relay.make_ssh_command(host, reader, ip, '/tmp/control')

    def test_remote_stdin_eof_terminates_reader_group_and_releases_lock(self):
        # Execute only the generated remote wrapper on localhost, with a fake
        # reader. No SSH, Docker, camera or robot is involved.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reader = root / 'reader'
            reader.write_text('#!/bin/sh\necho "{\\"time_ms\\":1}"\nsleep 60\n')
            reader.chmod(0o700)
            command = relay.make_ssh_command('unused', str(reader), 'test-' + root.name, '/tmp/unused', 2)
            remote = shlex.split(command[-1])[1:]
            first = subprocess.Popen(remote, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                self.assertIn(b'time_ms', first.stdout.readline())
                second = subprocess.run(remote, input=b'', capture_output=True, timeout=3)
                self.assertEqual(second.returncode, 75)
                first.stdin.close()
                self.assertEqual(first.wait(timeout=3), 0)
                third = subprocess.run(remote, input=b'', capture_output=True, timeout=3)
                self.assertNotEqual(third.returncode, 75)
            finally:
                relay.stop_process(first)

    def test_remote_wall_deadline_also_bounds_a_reader_that_never_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reader = root / 'reader'
            reader.write_text('#!/bin/sh\nexec sleep 60\n')
            reader.chmod(0o700)
            command = relay.make_ssh_command('unused', str(reader), 'timeout-' + root.name, '/tmp/unused', .05)
            remote = shlex.split(command[-1])[1:]
            process = subprocess.Popen(remote, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                self.assertEqual(process.wait(timeout=5), 124)
            finally:
                relay.stop_process(process)


if __name__ == '__main__':
    unittest.main()
