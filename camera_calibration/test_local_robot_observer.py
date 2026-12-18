"""Offline checks using temporary processes; no camera or robot is opened."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from capture_marker import LocalRobotObserver, RobotObserver, SSHRobotObserver, parse_args


def payload(**changes):
    result = dict(O_T_EE=np.eye(4).reshape(-1, order="F").tolist(),
                  F_T_EE=np.eye(4).reshape(-1, order="F").tolist(),
                  time_ms=1000, robot_mode=1, is_idle=True)
    result.update(changes)
    return result


class LocalReaderProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="local reader test ")
        self.addCleanup(self.temp.cleanup)

    def reader(self, body):
        path = Path(self.temp.name) / "reader with spaces"
        path.write_text(f"#!{Path(sys.executable).resolve()}\n" + body)
        path.chmod(0o700)
        args = SimpleNamespace(robot_frame="base", local_reader=str(path),
                               robot_ip="example.invalid", reader_duration_s=30.0)
        observer = LocalRobotObserver(args)
        self.addCleanup(observer.close)
        return observer

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(predicate(), "fake reader did not reach the expected state")

    def test_local_reader_preserves_payload_and_has_local_provenance(self):
        observer = self.reader(
            f"import time\nprint({json.dumps(payload())!r}, flush=True)\ntime.sleep(60)\n"
        )
        self.wait_for(lambda: len(observer.samples) == 1)
        sample = observer.samples[0]
        self.assertEqual(sample["O_T_EE_column_major"], payload()["O_T_EE"])
        self.assertEqual(sample["source_timestamp"]["domain"], "libfranka RobotState.time")
        self.assertEqual(sample["frame_id"], "base")
        self.assertEqual(observer.source, "libfranka.read via local subprocess")
        self.assertNotIn("ssh_host", observer.source_metadata)
        self.assertNotIn("remote_reader", observer.source_metadata)
        # Executable paths containing spaces must stay a single argv element.
        self.assertEqual(observer.process.args,
                         [str(Path(self.temp.name) / "reader with spaces"), "example.invalid", "30.0"])

    def test_early_process_exit_cannot_validate_a_capture(self):
        observer = self.reader("import sys\nprint('reader unavailable', file=sys.stderr)\nsys.exit(7)\n")
        self.wait_for(lambda: observer.spin_error is not None)
        now = time.monotonic()
        report = observer.evaluate(now, now, now)
        self.assertFalse(report["valid"])
        self.assertEqual(report["reader_returncode"], 7)
        self.assertIn("Local reader exited before observation validation completed", report["errors"])
        self.assertTrue(any("reader unavailable" in line for line in report["reader_stderr_tail"]))

    def test_watchdog_terminates_a_stalled_local_reader(self):
        observer = self.reader("import time\ntime.sleep(60)\n")
        observer._enforce_lifetime(0.01)
        self.wait_for(lambda: observer.process.poll() is not None)
        self.assertIn("wall-clock lifetime", observer.spin_error)

    def test_close_reaps_reader_and_stops_lifetime_thread(self):
        observer = self.reader("import time\ntime.sleep(60)\n")
        observer.close()
        self.assertIsNotNone(observer.process.poll())
        self.assertFalse(observer.deadline_thread.is_alive())
        self.assertFalse(observer.thread.is_alive())
        self.assertFalse(observer.stderr_thread.is_alive())


class ReaderValidationTests(unittest.TestCase):
    def observation(self, observer_type=LocalRobotObserver, changed=None):
        # Exercise shared parser/evaluation without opening any process/device.
        observer = observer_type.__new__(observer_type)
        observer._init_buffer("base")
        observer.source = "test read-only stream"
        observer.source_metadata = {}
        for i in range(14):
            data = payload(time_ms=1000 + 100 * i)
            if changed:
                changed(data, i)
            with mock.patch("capture_marker.time.monotonic", return_value=10 + 0.1 * i):
                observer._receive_line(json.dumps(data))
        return RobotObserver.evaluate(observer, 11.01, 11.3, 11.2)

    def test_local_and_ssh_share_stationary_acceptance(self):
        for kind in (LocalRobotObserver, SSHRobotObserver):
            with self.subTest(kind=kind.__name__):
                report = self.observation(kind)
                self.assertTrue(report["valid"], report["errors"])

    def test_non_idle_or_repeated_timestamp_still_rejects_local_capture(self):
        for change in (
            lambda data, i: data.update(is_idle=False) if i == 6 else None,
            lambda data, i: data.update(time_ms=1000) if i == 6 else None,
        ):
            report = self.observation(changed=change)
            self.assertFalse(report["valid"])

    def test_changed_tool_transform_still_rejects_local_capture(self):
        def change(data, i):
            if i == 6:
                data["F_T_EE"][12] = 0.001
        report = self.observation(changed=change)
        self.assertFalse(report["valid"])
        self.assertIn("Tool definition F_T_EE changed during capture", report["errors"])

    def test_local_capture_cli_requires_base_frame_and_absolute_reader(self):
        accepted = parse_args(["--with-robot", "--robot-source", "local", "--robot-frame", "base"])
        self.assertEqual(accepted.local_reader, "/opt/daniel/bin/robot_state_reader")
        for extra in (
            ["--robot-source", "local"],
            ["--with-robot", "--robot-source", "local"],
            ["--with-robot", "--robot-source", "local", "--robot-frame", "base", "--local-reader", "relative"],
            ["--with-robot", "--robot-source", "local", "--robot-frame", "base", "--reader-duration-s", "121"],
        ):
            with self.subTest(args=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(extra)


if __name__ == "__main__":
    unittest.main()
