#!/usr/bin/env python3
"""Interactive read-only calibration: SPACE captures, Q finishes the session.

Robot input is the station host's JSONL relay, never a control connection.
Host and container monotonic timestamps share the station's Linux clock.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation

import capture_marker as capture
from solve_eye_to_hand import difference


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    """Publish a complete JSON document, preserving the old one on failure."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class StreamRobotObserver(capture.RobotObserver):
    """Accept fresh, same-epoch measured poses from the host's bounded relay."""

    def __init__(self):
        self._init_buffer("base")
        self.lock = threading.RLock()
        self.source = "libfranka.read via station SSH relay"
        self.source_metadata = {"clock_basis": "station kernel CLOCK_MONOTONIC"}
        self.epoch = -1
        self.generation = 0
        self.connected = False
        self.message = "Waiting for robot relay"
        self.fatal_error = None
        self.session_tool = None
        self.last_receive = None
        self.last_source_ms = None
        self.thread = None

    def _clear(self, message):
        self.samples.clear()
        self.generation += 1
        self.spin_error = message
        self.message = message

    def feed(self, event, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            try:
                epoch = event["epoch"]
                if type(epoch) is not int or epoch < 0:
                    raise ValueError("Invalid connection epoch")
                if epoch < self.epoch:
                    return
                stamp = event["received_monotonic_s"]
                if type(stamp) not in (float, int) or not math.isfinite(stamp):
                    raise ValueError("Invalid relay receive timestamp")
                kind = event["type"]
                if kind == "connection":
                    # A delayed startup event still establishes stream order;
                    # only measured state payloads may establish freshness.
                    state = event["state"]
                    if state not in ("connecting", "connected", "disconnected", "error"):
                        raise ValueError("Invalid connection status")
                    if epoch != self.epoch:
                        self.last_receive = self.last_source_ms = None
                    self.epoch = epoch
                    self.connected = state == "connected"
                    self._clear(str(event.get("message") or state))
                    return
                if kind != "state" or epoch != self.epoch or not self.connected:
                    raise ValueError("State without a connected matching epoch")
                if not 0 <= now - stamp <= capture.MAX_RECEIVE_AGE_S:
                    raise ValueError("Stale relay data; waiting for fresh robot state")
                data = event["payload"]
                transform = capture.ReaderRobotObserver._matrix(data["O_T_EE"], "O_T_EE")
                tool = capture.ReaderRobotObserver._matrix(data["F_T_EE"], "F_T_EE")
                source_ms, mode = data["time_ms"], data["robot_mode"]
                if type(source_ms) is not int or source_ms < 0 or type(mode) is not int:
                    raise ValueError("Invalid robot source time or mode")
                # Multiple complete lines can arrive in the same host read.
                # Their shared receipt time is valid; source time must advance.
                if self.last_receive is not None and stamp < self.last_receive:
                    raise ValueError("Reversed relay receive timestamp")
                if self.last_source_ms is not None and source_ms <= self.last_source_ms:
                    raise ValueError("Repeated or reversed robot source time")
                if self.last_receive is not None and stamp - self.last_receive > capture.MAX_RECEIVE_AGE_S:
                    self._clear("Robot receive gap; rebuilding stable history")
                self.last_receive, self.last_source_ms = stamp, source_ms
                if self.session_tool is None:
                    self.session_tool = tool.copy()
                elif not np.allclose(tool, self.session_tool, atol=1e-9, rtol=0):
                    self.fatal_error = "F_T_EE changed: start a new calibration session"
                if self.fatal_error:
                    raise ValueError(self.fatal_error)
                if data.get("is_idle") is not True:
                    raise ValueError(f"Robot is not Idle (mode={mode})")
                self.samples.append({
                    "received_monotonic_s": stamp, "relay_received_monotonic_s": now,
                    "connection_epoch": epoch, "frame_id": "base",
                    "source_time_ns": source_ms * 10**6,
                    "source_timestamp": {"domain": "libfranka RobotState.time", "time_ms": source_ms},
                    "robot_mode": mode, "is_idle": True,
                    "T_base_ee": transform.tolist(), "F_T_EE": tool.tolist(),
                    "O_T_EE_column_major": data["O_T_EE"], "F_T_EE_column_major": data["F_T_EE"],
                    "position_m": transform[:3, 3].tolist(),
                    "quaternion_xyzw": Rotation.from_matrix(transform[:3, :3]).as_quat().tolist(),
                })
                self.spin_error = None
                self.message = "Robot Idle"
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self._clear(str(exc))

    def disconnected(self, message):
        with self.lock:
            self.connected = False
            self._clear(message)

    def evaluate(self, capture_start, capture_end, image_received):
        with self.lock:
            result = super().evaluate(capture_start, capture_end, image_received)
            result.update(connection_epoch=self.epoch, connection_generation=self.generation)
            start = capture_start - capture.STATIONARY_WINDOW_S
            preceding = [s for s in self.samples if s["received_monotonic_s"] <= start]
            result["samples"] = ([preceding[-1]] if preceding else []) + [
                s for s in self.samples if start < s["received_monotonic_s"] <= capture_end]
            if not self.connected or self.fatal_error:
                result["errors"].append(self.fatal_error or "Robot disconnected")
                result["valid"] = False
            return result

    def start(self, stream):
        self.thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self.thread.start()

    def _read(self, stream):
        # Use raw fd reads, not buffered readline after select (which can stall
        # despite complete lines already buffered in Python).
        buffer = b""
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(stream.fileno(), selectors.EVENT_READ)
                while not self.stop_event.is_set():
                    if not selector.select(.1):
                        continue
                    chunk = os.read(stream.fileno(), 65536)
                    if not chunk:
                        self.disconnected("Robot relay ended; restart the station command")
                        return
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        if len(line) > 16384:
                            raise ValueError("Oversized robot relay record")
                        try:
                            self.feed(json.loads(line))
                        except (ValueError, UnicodeError) as exc:
                            self.disconnected(f"Invalid relay JSON: {exc}")
                    if len(buffer) > 16384:
                        raise ValueError("Oversized incomplete robot relay record")
        except (OSError, ValueError) as exc:
            self.disconnected(f"Robot relay read failed: {exc}")

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


class CaptureWindow:
    """Bounded image window and capture qualification, independently testable."""

    def __init__(self, args, robot):
        self.args, self.robot = args, robot
        self.frames = deque(maxlen=args.frames)
        self.generation = robot.generation
        self.metadata = None
        self.fatal_error = None
        self.last_frame_number = self.last_camera_stamp = None

    def sync_connection(self):
        if self.generation != self.robot.generation:
            self.frames.clear()
            self.generation = self.robot.generation

    def add(self, report, raw, annotated, metadata):
        self.sync_connection()
        if self.metadata is None:
            self.metadata = copy.deepcopy(metadata)
        elif self.metadata != metadata:
            self.fatal_error = "Camera/intrinsics/marker changed: start a new session"
        number, stamp = report["color"]["frame_number"], report["color"]["timestamp_ms"]
        if (self.last_frame_number is not None and
                (number <= self.last_frame_number or stamp <= self.last_camera_stamp)):
            self.frames.clear()
            return
        self.last_frame_number, self.last_camera_stamp = number, stamp
        if self.frames and report["host_received_monotonic_s"] - self.frames[-1][0]["host_received_monotonic_s"] > .2:
            self.frames.clear()
        self.frames.append((report, raw, annotated))

    def candidate(self, accepted_poses, now=None):
        now = time.monotonic() if now is None else now
        self.sync_connection()
        error = self.fatal_error or self.robot.fatal_error
        if error:
            return None, error
        if len(self.frames) < self.args.frames:
            return None, f"Waiting for {self.args.frames} new camera frames / {self.robot.message}"
        reports = [f[0] for f in self.frames]
        if not 0 <= now - reports[-1]["host_received_monotonic_s"] <= .2:
            return None, "Camera data is stale"
        quality = capture.observation_window_quality(reports, self.args)
        if not quality["observation_passed"]:
            last_errors = reports[-1].get("errors", [])
            return None, (last_errors or quality["errors"])[0]
        selected_index = min((i for i, r in enumerate(reports) if r["observation_passed"]),
                             key=lambda i: reports[i]["undistorted_pixel_rms"])
        selected = reports[selected_index]
        robot_report = self.robot.evaluate(reports[0]["host_received_monotonic_s"], now,
                                           selected["host_received_monotonic_s"])
        if not robot_report["valid"]:
            return None, robot_report["errors"][0]
        if (robot_report["connection_generation"] != self.generation or
                robot_report["connection_generation"] != self.robot.generation):
            self.sync_connection()
            return None, "Robot reconnected: waiting for a new stable window"
        paired = robot_report["selected_pose"]
        transform = np.asarray(paired["T_base_ee"])
        for previous in accepted_poses:
            distance, angle = difference(transform, np.asarray(previous))
            if distance < .005 and angle < 2.:
                return None, "Pose already recorded: move at least 5 mm or rotate 2 deg"
        sample = {
            "schema_version": 1, "created_utc": utc_now(),
            "kind": "camera_marker_observation", "calibration_valid": False,
            "notice": "Stable paired observation; not a camera-to-base calibration",
            **copy.deepcopy(self.metadata),
            "opencv_version": cv2.__version__,
            "transform_convention": "T_destination_source maps source coordinates to destination; translation in meters",
            "pose_method": "SDK pixel deprojection -> normalized rays -> IPPE_SQUARE with identity K and no distortion",
            "selected_frame_index": selected_index,
            "frames": copy.deepcopy(reports),
            "T_camera_marker": selected["T_camera_marker"],
            "planar_pose_candidates": selected["planar_pose_candidates"],
            "planar_ambiguity": selected.get("planar_ambiguity"),
            "center_depth_m": selected.get("center_depth_m"),
            "color_timestamp": selected["color"], "depth_timestamp": selected["depth"],
            "T_base_ee": paired["T_base_ee"], "F_T_EE": paired["F_T_EE"],
            "O_T_EE_column_major": paired["O_T_EE_column_major"],
            "F_T_EE_column_major": paired["F_T_EE_column_major"],
            "robot_frame": "base", "robot_mode": paired["robot_mode"],
            "robot_state_source": self.robot.source,
            "robot_source_timestamp": paired["source_timestamp"],
            "robot_observation": robot_report,
            "quality": {**quality, "robot_pose_valid": True, "ready_for_hand_eye": True},
            "thresholds": {key: getattr(self.args, key) for key in (
                "min_edge_px", "max_rms_px", "min_pass_fraction", "max_marker_translation_jitter_mm",
                "max_marker_rotation_jitter_deg", "min_candidate_rms_gap_px",
                "ambiguity_translation_mm", "ambiguity_rotation_deg")},
            "errors": [],
        }
        for i, report in enumerate(sample["frames"]):
            report["index"] = i
        if robot_report["connection_generation"] != self.robot.generation:
            self.sync_connection()
            return None, "Robot connection changed while preparing capture"
        return (sample, [(f[1], f[2]) for f in self.frames]), "READY - SPACE to capture"


def save_capture(root, number, candidate, manifest):
    """Persist all images and JSON before adding this pose to the session."""
    sample, images = candidate
    sample = copy.deepcopy(sample)
    sample["sample_id"] = f"{manifest['session_id']}-pose-{number:03d}"
    samples = root / "samples"
    samples.mkdir(exist_ok=True)
    destination = samples / f"pose_{number:03d}"
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=f".pose_{number:03d}-", dir=samples))
    # On failure keep the partial evidence, but it is not an accepted sample.
    for index, pair in enumerate(images):
        for suffix, image in zip(("raw", "annotated"), pair):
            filename = f"frame_{index:02d}_{suffix}.png"
            if not cv2.imwrite(str(staging / filename), image):
                raise OSError(f"Failed to save {filename}")
            sample["frames"][index][f"{suffix}_image"] = filename
    for suffix, image in zip(("raw", "annotated"), images[sample["selected_frame_index"]]):
        if not cv2.imwrite(str(staging / f"{suffix}.png"), image):
            raise OSError(f"Failed to save selected {suffix}.png")
    atomic_json(staging / "sample.json", sample)
    staging.rename(destination)
    path = destination / "sample.json"
    record = {"source_session_path": str(path.relative_to(root)),
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "capture_gates_passed": True}
    new_manifest = {**manifest, "samples": [*manifest["samples"], record]}
    atomic_json(root / "session.json", new_manifest)
    return path, sample, new_manifest


class SolveWorker:
    """One solver, coalesced pending revision, and current-revision publication."""

    def __init__(self, root, session_id, solver=None):
        if solver is None:
            from solve_provisional_session import solve_provisional_session
            solver = solve_provisional_session
        self.root, self.session_id, self.solver = root, session_id, solver
        self.condition = threading.Condition()
        self.pending = None
        self.current_version = self.published_version = 0
        self.message = "Collect at least 4 distinct poses"
        self.closing = self.finished = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, paths):
        with self.condition:
            self.current_version = len(paths)
            if len(paths) >= 4:
                self.pending = (len(paths), tuple(paths))
            else:
                self.message = f"Collect {4 - len(paths)} more distinct poses"
            self.condition.notify_all()

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.pending is not None or self.closing)
                    if self.pending is None:
                        return
                    version, paths = self.pending
                    self.pending = None
                    self.message = f"Computing {version} poses (including leave-one-out)"
                output = self.root / "reports" / f"revision_{version:03d}"
                try:
                    calibration = self.solver(paths, {"session_id": self.session_id,
                                                     "session_root": str(self.root)}, output)
                    with self.condition:
                        if version == self.current_version:
                            atomic_json(self.root / "calibration.json", calibration)
                            self.published_version = version
                            rms = calibration["validation"]["training_mean_corner_rms_px"]
                            self.message = f"Reference saved: {version} poses, training RMS {rms:.3f} px"
                            print(f"{self.message}: {self.root / 'calibration.json'}", flush=True)
                except Exception as exc:
                    with self.condition:
                        if version == self.current_version:
                            self.message = f"Solve {version} poses failed: {exc}"
                            print(self.message, file=sys.stderr, flush=True)
                    try:
                        output.mkdir(parents=True, exist_ok=True)
                        error = output / "worker_error.json"
                        if not error.exists():
                            atomic_json(error, {"sample_count": version, "error": str(exc)})
                    except OSError:
                        pass
        finally:
            with self.condition:
                self.finished = True

    def finish(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()

    def close(self):
        self.finish()
        self.thread.join()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-source", choices=("stdin",), default="stdin")
    parser.add_argument("--output", type=Path, required=True, help="New session directory")
    parser.add_argument("--serial")
    parser.add_argument("--dictionary", default="DICT_6X6_50")
    parser.add_argument("--marker-id", type=int, default=2)
    parser.add_argument("--marker-size-m", type=float, default=.040)
    supplied = parser.parse_args(argv)
    # Keep capture gates identical to the existing one-shot collector.
    forwarded = ["--with-robot", "--robot-frame", "base", "--dictionary", supplied.dictionary,
                 "--marker-id", str(supplied.marker_id), "--marker-size-m", str(supplied.marker_size_m)]
    if supplied.serial:
        forwarded += ["--serial", supplied.serial]
    args = capture.parse_args(forwarded)
    args.robot_source, args.output = supplied.robot_source, supplied.output.resolve()
    return args


def make_detector(args):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    if args.marker_id >= len(dictionary.bytesList):
        raise ValueError("Marker ID is outside the chosen dictionary")
    if hasattr(cv2.aruco, "ArucoDetector"):
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        return cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers
    parameters = cv2.aruco.DetectorParameters_create()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)


def camera_start_diagnostics(sdk=rs):
    """Describe SDK-visible devices after a failed start, without opening streams."""
    report = {"sdk_version": getattr(sdk, "__version__", "unknown"), "visible_devices": []}
    try:
        context = sdk.context()
        for device in context.query_devices():
            info = {}
            for name in ("name", "serial_number", "physical_port", "usb_type_descriptor"):
                try:
                    key = getattr(sdk.camera_info, name)
                    if device.supports(key):
                        info[name] = device.get_info(key)
                except (RuntimeError, AttributeError) as exc:
                    info[name + "_error"] = str(exc)
            report["visible_devices"].append(info)
    except Exception as exc:
        report["enumeration_error"] = str(exc)
    return report


def main(argv=None):
    args = parse_args(argv)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "session_id": root.name, "created_utc": utc_now(), "samples": []}
    atomic_json(root / "session.json", manifest)
    robot = StreamRobotObserver()
    window = CaptureWindow(args, robot)
    writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-save")
    solver = None
    pending = None
    paths, poses = [], []
    pipeline = rs.pipeline()
    started = False
    camera_start_attempted = False
    fatal_error = None
    finishing = False
    window_closed = False
    result = 0
    title = "D405 Franka calibration - SPACE capture / Q finish"

    def poll_save():
        nonlocal pending, manifest, fatal_error
        if pending is not None and pending.done():
            try:
                path, sample, manifest = pending.result()
                paths.append(path)
                poses.append(sample["T_base_ee"])
                solver.submit(paths)
                print(f"Saved pose {len(paths)}: {path}", flush=True)
            except Exception as exc:
                fatal_error = f"Save failed: {exc}; finish and inspect session files"
                print(fatal_error, file=sys.stderr, flush=True)
            pending = None

    try:
        solver = SolveWorker(root, manifest["session_id"])
        detector = make_detector(args)
        robot.start(sys.stdin)
        config = rs.config()
        if args.serial:
            config.enable_device(args.serial)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        print(f"[calibration-camera] SDK serial filter: {args.serial or 'auto (mapped USB device)'}", flush=True)
        camera_start_attempted = True
        profile = pipeline.start(config)
        started = True
        serial = profile.get_device().get_info(rs.camera_info.serial_number)
        print(f"[calibration-camera] Connected SDK serial: {serial}", flush=True)
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1280, 720)
        last_image = np.zeros((720, 1280, 3), dtype=np.uint8)
        warmup = 0
        last_warmup_number = None
        print(f"Session: {root}\nSPACE records only while READY. Q/Esc finishes pending work.", flush=True)
        while True:
            poll_save()
            window.sync_connection()
            if finishing and pending is None:
                solver.finish()
                if solver.finished:
                    break
            frames = pipeline.poll_for_frames()
            if frames:
                received = time.monotonic()
                aligned = align.process(frames)
                color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
                if color and depth:
                    intr = color.profile.as_video_stream_profile().intrinsics
                    raw = np.asanyarray(color.get_data()).copy()
                    report, annotated = capture.detect_observation(raw, depth, intr, args, detector)
                    report.update(host_received_monotonic_s=received,
                                  color=capture.frame_metadata(color), depth=capture.frame_metadata(depth))
                    last_image = annotated
                    if warmup < args.warmup_frames:
                        if report["color"]["frame_number"] != last_warmup_number:
                            warmup += 1
                            last_warmup_number = report["color"]["frame_number"]
                    else:
                        metadata = {"camera_serial": serial, "camera_frame": "color_optical", "camera_stream": "color",
                                    "color_intrinsics": capture.intrinsics_json(intr), "depth_scale_m": depth_scale,
                                    "dictionary": args.dictionary, "marker_id": args.marker_id,
                                    "marker_size_m": args.marker_size_m, "corner_refinement": args.corner_refinement}
                        window.add(report, raw, annotated, metadata)
            candidate, message = window.candidate(poses)
            if warmup < args.warmup_frames:
                message = f"Camera warmup {warmup}/{args.warmup_frames}"
            if pending is not None:
                candidate, message = None, "Saving this pose..."
            if finishing:
                candidate, message = None, "Finishing: waiting for saved samples and latest computation..."
            if fatal_error:
                candidate, message = None, fatal_error
            display = last_image.copy()
            lines = [message, f"Recorded: {len(paths)} | JSON uses: {solver.published_version} poses | {robot.message}",
                     solver.message, "SPACE capture | Q / ESC finish | Fixed camera and rigid marker mount"]
            for i, line in enumerate(lines):
                y = display.shape[0] - 125 + i * 30
                cv2.rectangle(display, (0, y - 24), (display.shape[1], y + 5), (20, 20, 20), -1)
                cv2.putText(display, line[:150], (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55,
                            (70, 235, 70) if candidate and i == 0 else (220, 220, 240), 1, cv2.LINE_AA)
            if not window_closed:
                cv2.imshow(title, display)
                key = cv2.waitKey(10) & 0xff
                window_closed = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            else:
                time.sleep(.01)
                key = -1
            if key in (ord("q"), ord("Q"), 27) or window_closed:
                finishing = True
            elif key == ord(" ") and not finishing and pending is None and fatal_error is None:
                # Re-evaluate at the actual key event; a previous green frame
                # is not permission to save after the connection changed.
                fresh, reason = window.candidate(poses)
                if fresh is not None:
                    pending = writer.submit(save_capture, root, len(paths) + 1, fresh, copy.deepcopy(manifest))
                else:
                    print(f"Capture not saved: {reason}", flush=True)
    except KeyboardInterrupt:
        print("Finishing saved samples and pending solve...", flush=True)
        result = 130
    except Exception as exc:
        print(f"Calibration session error: {exc}", file=sys.stderr, flush=True)
        if camera_start_attempted and not started:
            diagnostics = {"error": str(exc), "requested_sdk_serial": args.serial,
                           **camera_start_diagnostics()}
            print("[calibration-camera] " + json.dumps(diagnostics, ensure_ascii=False),
                  file=sys.stderr, flush=True)
            try:
                atomic_json(root / "camera_start_error.json", diagnostics)
            except OSError as write_error:
                print(f"Could not save camera diagnostics: {write_error}", file=sys.stderr, flush=True)
        result = 2
    finally:
        robot.close()
        if started:
            try:
                pipeline.stop()
            except Exception as exc:
                print(f"Camera shutdown error: {exc}", file=sys.stderr, flush=True)
                if result == 0:
                    result = 2
        try:
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"Window shutdown error: {exc}", file=sys.stderr, flush=True)
            if result == 0:
                result = 2
        writer.shutdown(wait=True)
        poll_save()
        if solver is not None:
            solver.close()
        fatal_error = fatal_error or window.fatal_error or robot.fatal_error
        if fatal_error and result == 0:
            result = 2
        summary = {**manifest, "finished_utc": utc_now(), "exit_code": result,
                   "capture_error": fatal_error,
                   "published_sample_count": solver.published_version if solver else 0,
                   "solver_status": solver.message if solver else "not started"}
        atomic_json(root / "session.json", summary)
        if (root / "calibration.json").exists():
            print(f"Final reference ({summary['published_sample_count']} of {len(paths)} poses): {root / 'calibration.json'}", flush=True)
        else:
            print(f"No reference exported. Saved observations: {root}", flush=True)
    return result if not fatal_error else 2


if __name__ == "__main__":
    raise SystemExit(main())
