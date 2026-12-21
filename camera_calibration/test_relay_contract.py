"""Real local-pipe relay/observer contract test; no devices, Docker or SSH."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('calibration_relay_contract', ROOT / 'docker/calibration_relay.py')
relay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relay)


PRODUCER = r'''
import json, os, pathlib, sys, time
ready = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 12
while not ready.exists():
    if time.monotonic() > deadline:
        raise RuntimeError('Consumer did not finish importing')
    time.sleep(.01)
identity = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
started = time.monotonic()
for batch in range(50):
    records = []
    for offset in range(4):
        records.append(json.dumps({'O_T_EE': identity, 'F_T_EE': identity,
                                  'time_ms': (batch * 4 + offset) * 10,
                                  'robot_mode': 1, 'is_idle': True}) + '\n')
    # One write intentionally supplies several states with one host receipt.
    os.write(sys.stdout.fileno(), ''.join(records).encode())
    time.sleep(max(0., started + (batch + 1) * .04 - time.monotonic()))
'''


CONSUMER = r'''
import json, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
from live_calibrate import StreamRobotObserver

class RecordingObserver(StreamRobotObserver):
    def __init__(self):
        super().__init__()
        self.seen = set()
        self.cleared = []
        self.first_source_ms = {}
        self.same_receipt_batches = 0

    def feed(self, event, now=None):
        with self.lock:
            previous_count = len(self.samples)
            previous_epoch = self.epoch
            previous_stamp = self.last_receive
            super().feed(event, now=now)
            if event['type'] == 'connection' and previous_count and event['epoch'] != previous_epoch:
                assert not self.samples, 'Connection change retained old robot poses'
                self.cleared.append(event['epoch'])
            if event['type'] == 'state' and self.samples and not self.spin_error:
                self.first_source_ms.setdefault(event['epoch'], self.last_source_ms)
                if previous_epoch == event['epoch'] and previous_stamp == self.last_receive:
                    self.same_receipt_batches += 1

observer = RecordingObserver()
observer.start(sys.stdin.buffer)
pathlib.Path(sys.argv[2]).write_text('ready')
accepted = {}
deadline = time.monotonic() + 12
try:
    while time.monotonic() < deadline:
        with observer.lock:
            if len(observer.samples) > 1:
                last = observer.samples[-1]['received_monotonic_s']
                report = observer.evaluate(last - .6, time.monotonic(), last - .3)
                if report['valid']:
                    assert {row['connection_epoch'] for row in report['samples']} == {observer.epoch}
                    assert report['observed_window_s'] >= 1.59
                    accepted[observer.epoch] = {'count': report['sample_count'],
                                              'span': report['observed_window_s']}
            if len(accepted) >= 2:
                break
        time.sleep(.01)
    result = {'accepted': accepted, 'cleared_epochs': observer.cleared,
              'first_source_ms': observer.first_source_ms,
              'same_receipt_batches': observer.same_receipt_batches,
              'last_error': observer.spin_error}
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result))
    assert len(accepted) >= 2, result
    assert observer.cleared, result
    assert observer.same_receipt_batches > 0, result
finally:
    observer.close()
'''


class RelayContractTests(unittest.TestCase):
    def test_real_pipes_pair_stationary_states_then_reset_after_reader_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / 'consumer-ready'
            result = Path(folder) / 'result.json'
            consumer = [sys.executable, '-u', '-c', textwrap.dedent(CONSUMER),
                        str(ROOT / 'camera_calibration'), str(ready), str(result)]
            producer = [sys.executable, '-u', '-c', textwrap.dedent(PRODUCER), str(ready)]
            env = os.environ.copy()
            env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
            with patch.object(relay, 'stop_process', wraps=relay.stop_process) as stop:
                code = relay.run_session(consumer, producer, env=env, retry_delay=.05,
                                         reader_wall_timeout=15., idle_timeout=1.)
            data = json.loads(result.read_text())
            self.assertEqual(code, 0, data)
            self.assertEqual(len(data['accepted']), 2, data)
            self.assertGreater(data['same_receipt_batches'], 0)
            self.assertTrue(data['cleared_epochs'])
            for epoch in data['accepted']:
                self.assertEqual(data['first_source_ms'][epoch], 0)
                self.assertGreater(data['accepted'][epoch]['count'], 150)
            processes = [call.args[0] for call in stop.call_args_list if call.args[0] is not None]
            self.assertTrue(all(process.poll() is not None for process in processes))


if __name__ == '__main__':
    unittest.main()
