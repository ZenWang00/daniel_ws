"""Offline lifecycle/pairing checks; no camera, GUI, SSH or robot is opened."""
import copy
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import live_calibrate
from live_calibrate import (CaptureWindow, SolveWorker, StreamRobotObserver,
                            atomic_json, camera_start_diagnostics, parse_args, save_capture)


def payload(index=0, x=0., idle=True, tool_x=0.):
    pose, tool = np.eye(4), np.eye(4)
    pose[0, 3], tool[0, 3] = x, tool_x
    return {"O_T_EE": pose.reshape(-1, order="F").tolist(),
            "F_T_EE": tool.reshape(-1, order="F").tolist(),
            "time_ms": index * 10, "robot_mode": 1, "is_idle": idle}


def connect(observer, epoch=1, now=9.9, state="connected"):
    observer.feed({"type": "connection", "epoch": epoch, "state": state,
                   "message": state, "received_monotonic_s": now}, now=now)


def state(observer, index, now, epoch=1, **changes):
    observer.feed({"type": "state", "epoch": epoch, "received_monotonic_s": now,
                   "payload": payload(index, **changes)}, now=now)


def stable_observer(last=180):
    observer = StreamRobotObserver()
    connect(observer)
    for i in range(last + 1):
        state(observer, i, 10 + i * .01)
    return observer


def populate(window, start=11.2, number=1, bad_indices=()):
    transform = np.eye(4)
    transform[2, 3] = .4
    metadata = {"camera_serial": "synthetic", "camera_frame": "color_optical", "camera_stream": "color",
                "dictionary": "DICT_6X6_50", "marker_id": 2, "marker_size_m": .04,
                "color_intrinsics": {"width": 1280, "height": 720}, "corner_refinement": "apriltag"}
    for i in range(20):
        timestamp = start + i * .03
        frame = {"frame_number": number + i, "timestamp_ms": timestamp * 1000, "timestamp_domain": "hardware_clock"}
        report = {"host_received_monotonic_s": timestamp, "color": frame, "depth": dict(frame),
                  "observation_passed": i not in bad_indices, "errors": ["No marker"] if i in bad_indices else [],
                  "T_camera_marker": transform.tolist(), "undistorted_pixel_rms": .1 + i * .001,
                  "planar_pose_candidates": [{"T_camera_marker": transform.tolist(), "positive_depth": True,
                                               "undistorted_pixel_rms": .1 + i * .001}]}
        if i not in bad_indices:
            report["corners_px"] = [[0., 0.], [100., 0.], [100., 100.], [0., 100.]]
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        window.add(report, image, image.copy(), metadata)


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.args = parse_args(["--output", "/tmp/not-created-live-calibration-test"])
        self.robot = stable_observer()
        self.window = CaptureWindow(self.args, self.robot)
        populate(self.window)

    def test_stable_window_pairs_measured_pose_and_preserves_clock_sources(self):
        candidate, message = self.window.candidate([], now=11.81)
        self.assertIn("READY", message)
        sample, images = candidate
        self.assertTrue(sample["quality"]["ready_for_hand_eye"])
        self.assertEqual(len(images), 20)
        self.assertEqual(sample["robot_source_timestamp"]["domain"], "libfranka RobotState.time")
        self.assertEqual(sample["robot_observation"]["connection_epoch"], 1)
        self.assertGreater(len(sample["robot_observation"]["samples"]), 100)

    def test_unstable_robot_cannot_capture_even_when_images_are_stable(self):
        state(self.robot, 181, 11.81, x=.002)
        candidate, reason = self.window.candidate([], now=11.82)
        self.assertIsNone(candidate)
        self.assertIn("moved", reason)

    def test_reconnect_without_disconnected_frame_invalidates_image_window(self):
        connect(self.robot, epoch=2, now=11.81)
        state(self.robot, 0, 11.82, epoch=2)
        candidate, _ = self.window.candidate([], now=11.83)
        self.assertIsNone(candidate)
        self.assertEqual(len(self.window.frames), 0)
        self.assertEqual(len(self.robot.samples), 1)

    def test_old_epoch_cannot_restore_connection_or_poison_new_history(self):
        connect(self.robot, epoch=2, now=11.81)
        state(self.robot, 0, 11.82, epoch=2)
        generation = self.robot.generation
        connect(self.robot, epoch=1, now=11.83, state="disconnected")
        state(self.robot, 999, 11.84, epoch=1, tool_x=.5)
        self.assertTrue(self.robot.connected)
        self.assertEqual(self.robot.generation, generation)
        self.assertIsNone(self.robot.fatal_error)

    def test_non_idle_and_receive_gap_clear_both_histories(self):
        for changes, timestamp in (({"idle": False}, 11.81), ({}, 12.2)):
            with self.subTest(changes=changes):
                robot = stable_observer()
                window = CaptureWindow(self.args, robot)
                populate(window)
                state(robot, 181, timestamp, **changes)
                self.assertIsNone(window.candidate([], now=timestamp)[0])
                self.assertEqual(len(window.frames), 0)

    def test_stale_camera_and_current_key_time_are_checked(self):
        self.assertIsNone(self.window.candidate([], now=12.)[0])
        robot = stable_observer(last=170)
        window = CaptureWindow(self.args, robot)
        populate(window)
        candidate, reason = window.candidate([], now=11.95)
        self.assertIsNone(candidate)
        self.assertIn("Robot receive age", reason)

    def test_duplicate_pose_and_changed_tool_are_rejected(self):
        self.assertIn("already recorded", self.window.candidate([np.eye(4)], now=11.81)[1])
        state(self.robot, 181, 11.81, tool_x=.001)
        self.assertIn("F_T_EE changed", self.window.candidate([], now=11.82)[1])
        connect(self.robot, epoch=2, now=11.83)
        state(self.robot, 0, 11.84, epoch=2)
        self.assertIsNotNone(self.robot.fatal_error)

    def test_bad_frames_are_preserved_but_never_selected(self):
        window = CaptureWindow(self.args, self.robot)
        populate(window, bad_indices=(0, 3, 7, 8))
        candidate, message = window.candidate([], now=11.81)
        self.assertIsNotNone(candidate, message)
        self.assertEqual(candidate[0]["selected_frame_index"], 1)
        self.assertEqual(candidate[0]["quality"]["passed_frame_count"], 16)
        self.assertNotIn("corners_px", candidate[0]["frames"][0])

    def test_bad_frame_fraction_repeated_frames_and_metadata_change(self):
        window = CaptureWindow(self.args, self.robot)
        populate(window, bad_indices=range(5))
        self.assertIsNone(window.candidate([], now=11.81)[0])
        report, raw, annotation = self.window.frames[-1]
        self.window.add(report, raw, annotation, self.window.metadata)
        self.assertEqual(len(self.window.frames), 0)
        changed = copy.deepcopy(self.window.metadata)
        changed["marker_size_m"] = .041
        newer = copy.deepcopy(report)
        newer["color"].update(frame_number=50, timestamp_ms=11800)
        self.window.add(newer, raw, annotation, changed)
        self.assertIn("changed", self.window.candidate([], now=11.81)[1])

    def test_buffered_relay_state_is_not_retimestamped_as_fresh(self):
        self.robot.feed({"type": "state", "epoch": 1, "received_monotonic_s": 11.81,
                         "payload": payload(181)}, now=12.2)
        self.assertEqual(len(self.robot.samples), 0)
        self.assertIn("Stale", self.robot.spin_error)
        self.assertIsNone(self.window.candidate([], now=12.2)[0])

    def test_same_receipt_batch_accepts_advancing_robot_source_time(self):
        state(self.robot, 181, 11.81)
        state(self.robot, 182, 11.81)
        self.assertIsNone(self.robot.spin_error)
        self.assertEqual(self.robot.samples[-1]["source_timestamp"]["time_ms"], 1820)
        self.assertIsNotNone(self.window.candidate([], now=11.82)[0])
        state(self.robot, 182, 11.81)
        self.assertIn("source time", self.robot.spin_error)

    def test_delayed_connection_event_does_not_block_fresh_startup_states(self):
        observer = StreamRobotObserver()
        observer.feed({"type": "connection", "epoch": 1, "state": "connected",
                       "received_monotonic_s": 10.}, now=12.)
        observer.feed({"type": "state", "epoch": 1, "received_monotonic_s": 10.1,
                       "payload": payload(1)}, now=12.)
        self.assertEqual(len(observer.samples), 0)
        state(observer, 2, 12.01)
        self.assertEqual(len(observer.samples), 1)
        self.assertIsNone(observer.spin_error)

    def test_source_time_reset_only_allowed_on_new_connection_epoch(self):
        state(self.robot, 1, 11.81)
        self.assertIn("source time", self.robot.spin_error)
        connect(self.robot, epoch=2, now=11.82)
        state(self.robot, 0, 11.83, epoch=2)
        self.assertEqual(len(self.robot.samples), 1)
        self.assertIsNone(self.robot.spin_error)

    def test_pipe_reader_handles_multiple_lines_and_closes_without_eof(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0) as stream:
            robot = StreamRobotObserver()
            robot.start(stream)
            now = time.monotonic()
            lines = [{"type": "connection", "epoch": 1, "state": "connected", "received_monotonic_s": now},
                     {"type": "state", "epoch": 1, "received_monotonic_s": now + .000001,
                      "payload": payload(1)}]
            os.write(write_fd, b"".join((json.dumps(line) + "\n").encode() for line in lines))
            deadline = time.monotonic() + 2
            while not robot.samples and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertEqual(len(robot.samples), 1)
            robot.close()
            self.assertFalse(robot.thread.is_alive())
        os.close(write_fd)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        robot = stable_observer()
        window = CaptureWindow(parse_args(["--output", str(self.root)]), robot)
        populate(window)
        self.candidate = window.candidate([], now=11.81)[0]
        self.manifest = {"session_id": "synthetic-session", "samples": []}

    def test_images_and_manifest_commit_with_no_overwrite(self):
        path, sample, manifest = save_capture(self.root, 1, self.candidate, self.manifest)
        self.assertTrue(path.is_file())
        self.assertEqual(len(list(path.parent.glob("*.png"))), 42)
        self.assertEqual(sample["sample_id"], "synthetic-session-pose-001")
        self.assertEqual(manifest, json.loads((self.root / "session.json").read_text()))
        self.assertEqual(len(manifest["samples"]), 1)
        with self.assertRaises(FileExistsError):
            save_capture(self.root, 1, self.candidate, manifest)

    def test_disk_failure_never_accepts_partial_sample(self):
        atomic_json(self.root / "session.json", self.manifest)
        with patch("live_calibrate.cv2.imwrite", return_value=False), self.assertRaises(OSError):
            save_capture(self.root, 1, self.candidate, self.manifest)
        self.assertFalse((self.root / "samples/pose_001").exists())
        self.assertEqual(json.loads((self.root / "session.json").read_text())["samples"], [])

    def test_invalid_json_does_not_replace_existing_result(self):
        path = self.root / "calibration.json"
        atomic_json(path, {"complete": True})
        with self.assertRaises(ValueError):
            atomic_json(path, {"broken": float("nan")})
        self.assertEqual(json.loads(path.read_text()), {"complete": True})


class SolverLifecycleTests(unittest.TestCase):
    def test_gui_exit_and_camera_failure_drain_pending_capture_and_solver(self):
        for failure in (None, "unplug", "startup"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "session"
                args = parse_args(["--output", str(root)])
                robot = stable_observer()
                window = CaptureWindow(args, robot)
                populate(window)
                candidate = window.candidate([], now=11.81)[0]
                fake_window = Mock(fatal_error=None)
                fake_window.candidate.return_value = (candidate, "READY")
                fake_robot = Mock(fatal_error=None, message="Robot Idle")
                solver = SimpleNamespace(finished=False, published_version=0, message="Collect more poses")
                solver.submit = Mock()
                solver.close = Mock()
                solver.finish = lambda: setattr(solver, "finished", True)
                pipeline = Mock()
                pipeline.start.return_value.get_device.return_value.get_info.return_value = "synthetic"
                pipeline.start.return_value.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = .001
                pipeline.poll_for_frames.side_effect = [False, RuntimeError("Camera unplugged")] if failure == "unplug" else None
                if failure != "unplug":
                    pipeline.poll_for_frames.return_value = False
                else:
                    pipeline.stop.side_effect = RuntimeError("USB shutdown failed")
                if failure == "startup":
                    pipeline.start.side_effect = RuntimeError("No device connected")
                def delayed_save(*arguments):
                    time.sleep(.04)
                    return save_capture(*arguments)
                keys = iter((ord(" "), ord("q")))
                with ExitStack() as stack:
                    for target, value in (("parse_args", args), ("StreamRobotObserver", fake_robot),
                                          ("CaptureWindow", fake_window), ("SolveWorker", solver),
                                          ("make_detector", Mock()), ("rs.pipeline", pipeline)):
                        stack.enter_context(patch("live_calibrate." + target, return_value=value))
                    for function in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows"):
                        stack.enter_context(patch("live_calibrate.cv2." + function))
                    stack.enter_context(patch("live_calibrate.cv2.waitKey", side_effect=lambda _: next(keys, ord("q"))))
                    stack.enter_context(patch("live_calibrate.cv2.getWindowProperty", return_value=1))
                    stack.enter_context(patch("live_calibrate.save_capture", side_effect=delayed_save))
                    probe = stack.enter_context(patch("live_calibrate.camera_start_diagnostics", return_value={
                        "sdk_version": "fake", "visible_devices": [{"serial_number": "optical-456"}]}))
                    stack.enter_context(patch("sys.stdout", io.StringIO()))
                    stack.enter_context(patch("sys.stderr", io.StringIO()))
                    code = live_calibrate.main([])
                self.assertEqual(code, 2 if failure else 0)
                solver.close.assert_called_once()
                if failure == "startup":
                    probe.assert_called_once()
                    solver.submit.assert_not_called()
                    diagnostics = json.loads((root / "camera_start_error.json").read_text())
                    self.assertEqual(diagnostics["error"], "No device connected")
                    self.assertIsNone(diagnostics["requested_sdk_serial"])
                    self.assertEqual(diagnostics["visible_devices"][0]["serial_number"], "optical-456")
                else:
                    probe.assert_not_called()
                    solver.submit.assert_called_once()
                    self.assertEqual(len(json.loads((root / "session.json").read_text())["samples"]), 1)
                    self.assertTrue((root / "samples/pose_001/sample.json").is_file())
                fake_robot.close.assert_called_once()

    def test_camera_diagnostics_report_sdk_id_and_enumeration_failure_without_streaming(self):
        camera_info = SimpleNamespace(name="name", serial_number="serial", physical_port="port", usb_type_descriptor="usb")
        device = SimpleNamespace(supports=lambda key: key in ("name", "serial"),
                                 get_info=lambda key: {"name": "Intel RealSense D405", "serial": "optical-456"}[key])
        context = SimpleNamespace(query_devices=lambda: [device])
        sdk = SimpleNamespace(__version__="fake", camera_info=camera_info, context=lambda: context)
        self.assertEqual(camera_start_diagnostics(sdk)["visible_devices"],
                         [{"name": "Intel RealSense D405", "serial_number": "optical-456"}])
        sdk.context = Mock(side_effect=RuntimeError("device access denied"))
        self.assertIn("device access denied", camera_start_diagnostics(sdk)["enumeration_error"])

    def test_older_slow_result_cannot_publish_over_new_revision_and_finish_drains(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            started, release = threading.Event(), threading.Event()
            calls = []
            def solve(paths, metadata, output):
                calls.append(len(paths))
                if len(paths) == 4:
                    started.set()
                    if not release.wait(3):
                        raise RuntimeError("test timeout")
                return {"dataset": {"sample_count": len(paths)},
                        "validation": {"training_mean_corner_rms_px": .1}}
            worker = SolveWorker(root, "test", solver=solve)
            worker.submit(list(range(3)))
            worker.submit(list(range(4)))
            self.assertTrue(started.wait(2))
            worker.submit(list(range(5)))
            worker.submit(list(range(6)))
            worker.finish()
            release.set()
            worker.thread.join(3)
            self.assertTrue(worker.finished)
            self.assertEqual(calls, [4, 6])
            self.assertEqual(worker.published_version, 6)
            self.assertEqual(json.loads((root / "calibration.json").read_text())["dataset"]["sample_count"], 6)

    def test_solver_failure_preserves_old_result_and_writes_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / "calibration.json", {"previous": True})
            def solve(*args):
                raise ValueError("insufficient rotation span")
            worker = SolveWorker(root, "test", solver=solve)
            worker.submit(list(range(4)))
            worker.close()
            self.assertIn("insufficient rotation", worker.message)
            self.assertEqual(json.loads((root / "calibration.json").read_text()), {"previous": True})
            self.assertTrue((root / "reports/revision_004/worker_error.json").exists())


if __name__ == "__main__":
    unittest.main()
