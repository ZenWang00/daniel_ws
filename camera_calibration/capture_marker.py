#!/usr/bin/env python3
"""Read-only D405 marker observations; this does not produce a base calibration."""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


ROBOT_TOPIC = "/franka_robot_state_broadcaster/current_pose"
ROBOT_FRAME = "fr3_link0"
MAX_RECEIVE_AGE_S = 0.2
STATIONARY_WINDOW_S = 1.0
MAX_TRANSLATION_M = 0.001
MAX_ROTATION_DEG = 0.2


def intrinsics_json(intr):
    return {
        "width": intr.width, "height": intr.height,
        "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
        "distortion_model": str(intr.model), "coeffs": list(intr.coeffs),
    }


def normalized_rays(corners_px, intr):
    """Use the SDK's actual model, including inverse_brown_conrady."""
    rays = np.array([
        rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.0)
        for x, y in np.asarray(corners_px).reshape(-1, 2)
    ], dtype=np.float64)
    if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0):
        raise ValueError("SDK deprojection returned invalid rays")
    return np.ascontiguousarray(rays[:, :2] / rays[:, 2, None])


def estimate_marker_pose(corners_px, intr, marker_size_m):
    """Return both IPPE candidates, sorted by RMS; transforms map marker to camera."""
    half = marker_size_m / 2.0
    points = np.array([
        [-half, half, 0], [half, half, 0],
        [half, -half, 0], [-half, -half, 0],
    ], dtype=np.float64)
    normalized = normalized_rays(corners_px, intr)
    result = cv2.solvePnPGeneric(
        points, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    candidates = []
    for rvec, tvec in zip(result[1], result[2]):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = tvec.ravel()
        depths = (rotation @ points.T + tvec.reshape(3, 1))[2]
        projected, _ = cv2.projectPoints(points, rvec, tvec, np.eye(3), None)
        residual = projected.reshape(-1, 2) - normalized
        # This is residual in an ideal undistorted pixel plane, not raw pixels.
        pixel_residual = residual * np.array([intr.fx, intr.fy])
        candidates.append({
            "T_camera_marker": transform.tolist(),
            "rvec": rvec.ravel().tolist(), "tvec_m": tvec.ravel().tolist(),
            "positive_depth": bool(np.all(depths > 0)),
            "corner_depths_m": depths.tolist(),
            "normalized_rms": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
            "undistorted_pixel_rms": float(np.sqrt(np.mean(np.sum(pixel_residual ** 2, axis=1)))),
        })
    return sorted(candidates, key=lambda item: item["undistorted_pixel_rms"])


def pose_spread(transforms):
    matrices = np.asarray(transforms, dtype=float)
    if len(matrices) < 2:
        return {"translation_diameter_m": 0.0, "rotation_diameter_deg": 0.0}
    quaternions = Rotation.from_matrix(matrices[:, :3, :3]).as_quat()
    cosine = np.clip(np.min(np.abs(quaternions @ quaternions.T)), 0.0, 1.0)
    return {
        "translation_diameter_m": float(np.max(pdist(matrices[:, :3, 3]))),
        "rotation_diameter_deg": float(np.degrees(2.0 * np.arccos(cosine))),
    }


class RobotObserver:
    """Only subscribes to measured PoseStamped; creates no robot command clients."""

    def __init__(self, expected_frame=ROBOT_FRAME):
        os.environ.setdefault("ROS_DOMAIN_ID", "77")
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data

        self.rclpy = rclpy
        self._init_buffer(expected_frame)
        self.source = "ROS PoseStamped subscription"
        self.source_metadata = {"topic": ROBOT_TOPIC, "ros_domain_id": os.environ.get("ROS_DOMAIN_ID")}
        rclpy.init(args=[])
        self.node = rclpy.create_node(
            "d405_marker_observer", enable_rosout=False, start_parameter_services=False,
        )
        self.subscription = self.node.create_subscription(
            PoseStamped, ROBOT_TOPIC, self._receive, qos_profile_sensor_data,
        )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _init_buffer(self, expected_frame):
        self.expected_frame = expected_frame
        self.samples = deque(maxlen=20000)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.spin_error = None

    def _spin(self):
        try:
            while not self.stop_event.is_set() and self.rclpy.ok():
                self.executor.spin_once(timeout_sec=0.05)
        except Exception as exc:
            self.spin_error = str(exc)

    def _receive(self, message):
        p, q = message.pose.position, message.pose.orientation
        position = np.array([p.x, p.y, p.z], dtype=float)
        quaternion = np.array([q.x, q.y, q.z, q.w], dtype=float)
        sample = {
            "received_monotonic_s": time.monotonic(),
            "frame_id": message.header.frame_id,
            "stamp": {"sec": int(message.header.stamp.sec),
                      "nanosec": int(message.header.stamp.nanosec)},
            "source_time_ns": int(message.header.stamp.sec) * 10**9 + int(message.header.stamp.nanosec),
            "source_timestamp": {"domain": "ROS header stamp", "sec": int(message.header.stamp.sec),
                                 "nanosec": int(message.header.stamp.nanosec)},
        }
        if message.header.frame_id != self.expected_frame:
            sample["error"] = f"Expected frame {self.expected_frame}, received {message.header.frame_id!r}"
        elif not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            sample["error"] = "Non-finite robot pose"
        elif abs(np.linalg.norm(quaternion) - 1.0) > 0.01:
            sample["error"] = "Invalid robot quaternion norm"
        else:
            quaternion /= np.linalg.norm(quaternion)
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
            transform[:3, 3] = position
            sample.update(T_base_ee=transform.tolist(), position_m=position.tolist(),
                          quaternion_xyzw=quaternion.tolist())
        with self.lock:
            self.samples.append(sample)

    def wait_for_history(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self.lock:
                if (len(self.samples) >= 2 and
                        self.samples[-1]["received_monotonic_s"] -
                        self.samples[0]["received_monotonic_s"] >= STATIONARY_WINDOW_S):
                    return
            if self.spin_error:
                return
            time.sleep(0.05)

    def evaluate(self, capture_start, capture_end, image_received):
        """Require stationary coverage from 1 s before capture through its end."""
        with self.lock:
            all_samples = list(self.samples)
        start = capture_start - STATIONARY_WINDOW_S
        before = [s for s in all_samples if s["received_monotonic_s"] <= start]
        window = ([before[-1]] if before else []) + [
            s for s in all_samples if start < s["received_monotonic_s"] <= capture_end
        ]
        report = {
            "valid": False, "source": self.source, "required_frame": self.expected_frame,
            **self.source_metadata,
            "freshness_basis": "local monotonic receive time; no subtraction between source clock domains",
            "window_start_monotonic_s": start, "window_end_monotonic_s": capture_end,
            "sample_count": len(window), "required_static_window_s": STATIONARY_WINDOW_S,
            "max_allowed_receive_age_s": MAX_RECEIVE_AGE_S,
            "max_allowed_translation_m": MAX_TRANSLATION_M,
            "max_allowed_rotation_deg": MAX_ROTATION_DEG,
            "errors": [],
        }
        errors = report["errors"]
        if self.spin_error:
            errors.append(f"Robot state reader failed: {self.spin_error}")
        if len(window) < 2 or not before:
            errors.append("No complete robot history covering the capture and its preceding 1 s")
        if any("error" in s for s in window):
            errors.extend(sorted({s["error"] for s in window if "error" in s}))
        if len(window) >= 2:
            times = np.array([s["received_monotonic_s"] for s in window])
            report["observed_window_s"] = float(times[-1] - times[0])
            report["latest_receive_age_s"] = float(capture_end - times[-1])
            report["max_receive_gap_s"] = float(np.max(np.diff(times)))
            if capture_end - times[-1] > MAX_RECEIVE_AGE_S:
                errors.append("Robot receive age exceeds 0.2 s")
            if np.max(np.diff(times)) > MAX_RECEIVE_AGE_S:
                errors.append("Robot receive gap exceeds 0.2 s within the stationary window")
            if not any("error" in s for s in window):
                positions = np.array([s["position_m"] for s in window])
                quaternions = np.array([s["quaternion_xyzw"] for s in window])
                translation = float(np.max(pdist(positions)))
                cosine = np.clip(np.min(np.abs(quaternions @ quaternions.T)), 0.0, 1.0)
                angle = float(np.degrees(2.0 * np.arccos(cosine)))
                report.update(translation_diameter_m=translation, rotation_diameter_deg=angle)
                if translation > MAX_TRANSLATION_M or angle > MAX_ROTATION_DEG:
                    errors.append("Robot moved more than 1 mm or 0.2 degrees during capture")
                stamps = [s["source_time_ns"] for s in window]
                if any(b <= a for a, b in zip(stamps, stamps[1:])):
                    errors.append("Robot source stamps are repeated or out of order")
                if any("F_T_EE" in s for s in window):
                    if not all("F_T_EE" in s for s in window):
                        errors.append("Tool definition F_T_EE is missing from some robot samples")
                    else:
                        tools = np.array([s["F_T_EE"] for s in window])
                        report["F_T_EE_max_element_change"] = float(np.max(np.abs(tools - tools[0])))
                        if report["F_T_EE_max_element_change"] > 1e-9:
                            errors.append("Tool definition F_T_EE changed during capture")
        preceding_image = [s for s in window if s["received_monotonic_s"] <= image_received]
        paired = preceding_image[-1] if preceding_image else None
        if paired is None or "error" in paired:
            errors.append("No valid measured robot pose preceding the selected image")
        else:
            report["selected_pose_receive_age_s"] = image_received - paired["received_monotonic_s"]
            if report["selected_pose_receive_age_s"] > MAX_RECEIVE_AGE_S:
                errors.append("Selected image's robot receive age exceeds 0.2 s")
            report["selected_pose"] = paired
        report["valid"] = not errors
        if any("robot_mode" in s for s in window):
            report["robot_modes"] = sorted({s["robot_mode"] for s in window if "robot_mode" in s})
        return report

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class ReaderRobotObserver(RobotObserver):
    """Validate the finite libfranka reader stream, independent of its transport."""

    def __init__(self, args, command, *, source, metadata, reader_label):
        self._init_buffer(args.robot_frame)
        self.source = source
        self.reader_label = reader_label
        self.source_metadata = {
            **metadata, "robot_ip": args.robot_ip,
            "reader_duration_s": args.reader_duration_s,
            "pose_semantics": "Measured libfranka O_T_EE; original column-major payload retained",
        }
        self.stderr_tail = deque(maxlen=20)
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.thread = threading.Thread(target=self._read_stdout, daemon=True)
        self.stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self.thread.start()
        self.stderr_thread.start()

    @staticmethod
    def _matrix(values, name):
        flat = np.asarray(values, dtype=float)
        if flat.shape != (16,) or not np.isfinite(flat).all():
            raise ValueError(f"Invalid {name} column-major array")
        matrix = flat.reshape(4, 4, order="F")
        rotation = matrix[:3, :3]
        if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0) or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0) or
                not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
            raise ValueError(f"{name} is not a rigid homogeneous transform")
        return matrix

    def _receive_line(self, line):
        received = time.monotonic()
        payload = json.loads(line)
        transform = self._matrix(payload["O_T_EE"], "O_T_EE")
        tool = self._matrix(payload["F_T_EE"], "F_T_EE")
        source_ms = payload["time_ms"]
        mode = payload["robot_mode"]
        if type(source_ms) is not int or source_ms < 0 or type(mode) is not int:
            raise ValueError("Invalid libfranka source time or robot mode")
        sample = {
            "received_monotonic_s": received, "frame_id": self.expected_frame,
            "source_time_ns": source_ms * 10**6,
            "source_timestamp": {"domain": "libfranka RobotState.time", "time_ms": source_ms},
            "robot_mode": mode, "is_idle": payload.get("is_idle") is True,
            "T_base_ee": transform.tolist(), "F_T_EE": tool.tolist(),
            "O_T_EE_column_major": payload["O_T_EE"], "F_T_EE_column_major": payload["F_T_EE"],
            "position_m": transform[:3, 3].tolist(),
            "quaternion_xyzw": Rotation.from_matrix(transform[:3, :3]).as_quat().tolist(),
        }
        if not sample["is_idle"]:
            sample["error"] = f"Robot is not Idle (libfranka robot_mode={mode}); sample rejected"
        with self.lock:
            self.samples.append(sample)

    def _read_stdout(self):
        try:
            for line in self.process.stdout:
                if self.stop_event.is_set():
                    return
                if len(line) > 16384:
                    raise ValueError("Oversized robot state JSON line")
                self._receive_line(line)
            if not self.stop_event.is_set():
                return_code = self.process.wait(timeout=2.0)
                self.spin_error = self.spin_error or (
                    f"{self.reader_label} reader ended during observation (exit {return_code})"
                )
        except Exception as exc:
            if not self.stop_event.is_set():
                self.spin_error = self.spin_error or str(exc)

    def _read_stderr(self):
        for line in self.process.stderr:
            self.stderr_tail.append(line.rstrip()[:1000])

    def evaluate(self, capture_start, capture_end, image_received):
        report = super().evaluate(capture_start, capture_end, image_received)
        report["reader_returncode"] = self.process.poll()
        report["reader_stderr_tail"] = list(self.stderr_tail)
        if report["reader_returncode"] is not None:
            report["errors"].append(f"{self.reader_label} reader exited before observation validation completed")
        report["valid"] = not report["errors"]
        return report

    def close(self):
        self.stop_event.set()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3.0)
        self.thread.join(timeout=2.0)
        self.stderr_thread.join(timeout=2.0)
        self.process.stdout.close()
        self.process.stderr.close()


class SSHRobotObserver(ReaderRobotObserver):
    """Read JSON over SSH; creates no ROS node or robot command clients."""

    def __init__(self, args):
        remote = "exec " + shlex.join([args.remote_reader, args.robot_ip, str(args.reader_duration_s)])
        command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
                   "-o", "ControlMaster=no", "-o", f"ControlPath={args.ssh_control_path}",
                   "--", args.ssh_host, remote]
        super().__init__(args, command, source="libfranka.read via SSH",
                         metadata={"ssh_host": args.ssh_host, "remote_reader": args.remote_reader},
                         reader_label="SSH")


class LocalRobotObserver(ReaderRobotObserver):
    """Run the same read-only reader locally, with a wall-clock lifetime limit."""

    def __init__(self, args):
        if args.robot_frame != "base":
            raise ValueError("Local measured O_T_EE requires robot frame base")
        if not Path(args.local_reader).is_absolute():
            raise ValueError("Local reader must be an absolute path")
        if not np.isfinite(args.reader_duration_s) or not 0 < args.reader_duration_s <= 120:
            raise ValueError("Reader duration must be greater than 0 and at most 120 seconds")
        command = [args.local_reader, args.robot_ip, str(args.reader_duration_s)]
        super().__init__(args, command, source="libfranka.read via local subprocess",
                         metadata={"local_reader": args.local_reader}, reader_label="Local")
        # The C++ duration starts after connecting. Bound connection stalls too.
        self.deadline_thread = threading.Thread(
            target=self._enforce_lifetime, args=(args.reader_duration_s + 3.0,), daemon=True,
        )
        self.deadline_thread.start()

    def _enforce_lifetime(self, timeout_s):
        if self.stop_event.wait(timeout_s) or self.process.poll() is not None:
            return
        self.spin_error = "Local reader exceeded its wall-clock lifetime"
        self.process.terminate()
        try:
            self.process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3.0)

    def close(self):
        super().close()
        self.deadline_thread.join(timeout=2.0)


def frame_metadata(frame):
    return {"timestamp_ms": float(frame.get_timestamp()),
            "timestamp_domain": str(frame.get_frame_timestamp_domain()),
            "frame_number": int(frame.get_frame_number())}


def detect_observation(image, depth, intr, args, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector(gray)
    annotated = image.copy()
    found_ids = [] if ids is None else ids.ravel().astype(int).tolist()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
    report = {"detected_ids": found_ids, "rejected_quad_count": len(rejected),
              "observation_passed": False, "errors": [], "planar_pose_candidates": []}
    matches = [i for i, marker_id in enumerate(found_ids) if marker_id == args.marker_id]
    if len(matches) != 1:
        report["errors"].append(
            f"Expected one marker ID {args.marker_id}; found {len(matches)}. "
            "Check dictionary, full black border, focus/exposure, and marker distance."
        )
        return report, annotated
    detected_corners = np.asarray(corners[matches[0]], dtype=np.float64).reshape(4, 2)
    edge_lengths = np.linalg.norm(detected_corners - np.roll(detected_corners, -1, axis=0), axis=1)
    report.update(corners_px=detected_corners.tolist(), min_edge_px=float(edge_lengths.min()))
    center = detected_corners.mean(axis=0)
    # The streams can have different intrinsics despite sharing the left imager.
    # Depth is explicitly aligned to color before this pixel lookup.
    u, v = np.rint(center).astype(int)
    if 0 <= u < depth.get_width() and 0 <= v < depth.get_height():
        distance = float(depth.get_distance(int(u), int(v)))
        report["center_depth_m"] = distance if distance > 0 else None
    candidates = estimate_marker_pose(detected_corners, intr, args.marker_size_m)
    report["planar_pose_candidates"] = candidates
    positive = [candidate for candidate in candidates if candidate["positive_depth"]]
    report["multiple_positive_depth_candidates"] = len(positive) > 1
    report["planar_ambiguity"] = {"ambiguous": False, "positive_candidate_count": len(positive)}
    if not positive:
        report["errors"].append("No finite IPPE candidate with all corners in front of the camera")
    else:
        best = positive[0]
        report.update(T_camera_marker=best["T_camera_marker"],
                      undistorted_pixel_rms=best["undistorted_pixel_rms"])
        if best["undistorted_pixel_rms"] > args.max_rms_px:
            report["errors"].append(f"Undistorted RMS exceeds {args.max_rms_px:g} px")
        if len(positive) > 1:
            separation = pose_spread([positive[0]["T_camera_marker"], positive[1]["T_camera_marker"]])
            gap = positive[1]["undistorted_pixel_rms"] - best["undistorted_pixel_rms"]
            significant = (separation["translation_diameter_m"] > args.ambiguity_translation_mm / 1000 or
                           separation["rotation_diameter_deg"] > args.ambiguity_rotation_deg)
            ambiguous = significant and gap < args.min_candidate_rms_gap_px
            report["planar_ambiguity"].update(ambiguous=ambiguous, rms_gap_px=gap, **separation)
            if ambiguous:
                report["errors"].append("Planar candidates have similar residuals but different poses; change marker angle and recapture")
    if report["min_edge_px"] < args.min_edge_px:
        report["errors"].append(f"Marker shortest edge is below {args.min_edge_px:g} px; move marker closer")
    report["observation_passed"] = not report["errors"]
    rms = report.get("undistorted_pixel_rms")
    label = f"id={args.marker_id} edge={edge_lengths.min():.1f}px RMS={rms:.3f}px" if rms is not None else "No positive-depth pose"
    cv2.putText(annotated, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 180, 0) if report["observation_passed"] else (0, 0, 255), 2)
    return report, annotated


def observation_window_quality(frames, args):
    passed = [frame for frame in frames if frame["observation_passed"]]
    fraction = len(passed) / len(frames) if frames else 0.0
    quality = {
        "observation_passed": False, "passed_frame_count": len(passed),
        "total_frame_count": len(frames), "passed_frame_fraction": fraction,
        "minimum_pass_fraction": args.min_pass_fraction,
        "planar_ambiguity_screen_passed": bool(passed),
        "ambiguity_note": "Candidate screening is not proof of correct base calibration; validate across diverse poses",
        "errors": [],
    }
    if fraction < args.min_pass_fraction:
        quality["errors"].append(f"Only {len(passed)}/{len(frames)} frames passed; at least {args.min_pass_fraction:.0%} required")
    if len(passed) < 2:
        quality["errors"].append("At least two accepted observations are required to measure pose stability")
    else:
        spread = pose_spread([frame["T_camera_marker"] for frame in passed])
        quality["marker_pose_spread"] = spread
        if (spread["translation_diameter_m"] > args.max_marker_translation_jitter_mm / 1000 or
                spread["rotation_diameter_deg"] > args.max_marker_rotation_jitter_deg):
            quality["errors"].append("Marker pose changes exceed the permitted jitter; improve image quality and keep marker static")
    quality["observation_passed"] = not quality["errors"]
    quality["planar_ambiguity_resolved"] = quality["observation_passed"]
    quality["planar_ambiguity_criterion"] = (
        "For accepted frames, reject two positive-depth candidates when their RMS gap is below "
        "the configured threshold and their translation or rotation separation is significant; "
        "also require the configured frame pass fraction and pose stability. This is a screening result."
    )
    return quality


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="Camera serial; omit to use SDK device selection")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dictionary", default="DICT_6X6_50")
    parser.add_argument("--corner-refinement", choices=("apriltag", "subpix", "contour", "none"),
                        default="apriltag", help="Corner detector/refinement; marker dictionary is unchanged")
    parser.add_argument("--marker-id", type=int, default=2)
    parser.add_argument("--marker-size-m", type=float, default=0.040)
    parser.add_argument("--warmup-frames", type=int, default=60)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--min-edge-px", type=float, default=50.0)
    parser.add_argument("--max-rms-px", type=float, default=1.0)
    parser.add_argument("--min-pass-fraction", type=float, default=0.8)
    parser.add_argument("--max-marker-translation-jitter-mm", type=float, default=2.0)
    parser.add_argument("--max-marker-rotation-jitter-deg", type=float, default=1.0)
    parser.add_argument("--min-candidate-rms-gap-px", type=float, default=0.25)
    parser.add_argument("--ambiguity-translation-mm", type=float, default=2.0)
    parser.add_argument("--ambiguity-rotation-deg", type=float, default=2.0)
    parser.add_argument("--output", type=Path, help="New output directory; default: project tmp/d405-calibration/<UTC timestamp>")
    parser.add_argument("--with-robot", action="store_true", help="Read measured robot state using the selected source")
    parser.add_argument("--robot-source", choices=("ros", "ssh", "local"), default="ros")
    parser.add_argument("--robot-frame", default=ROBOT_FRAME,
                        help="Exact expected measured frame_id; verified real broadcaster uses base")
    parser.add_argument("--robot-timeout-s", type=float, default=8.0)
    parser.add_argument("--ssh-host", default="franka@192.168.50.1")
    parser.add_argument("--remote-reader", default="/tmp/d405-calibration/robot_state_reader")
    parser.add_argument("--local-reader", default="/opt/daniel/bin/robot_state_reader",
                        help="Absolute path to the finite read-only libfranka reader on this machine")
    parser.add_argument("--robot-ip", default="172.16.0.2")
    parser.add_argument("--ssh-control-path", default=str(Path.home() / ".ssh/franka-stream-%r@%h:%p"))
    parser.add_argument("--reader-duration-s", type=float, default=30.0)
    args = parser.parse_args(argv)
    positive = (args.width, args.height, args.fps, args.frames, args.marker_size_m,
                args.min_edge_px, args.max_rms_px, args.robot_timeout_s, args.min_pass_fraction,
                args.max_marker_translation_jitter_mm, args.max_marker_rotation_jitter_deg,
                args.min_candidate_rms_gap_px, args.ambiguity_translation_mm, args.ambiguity_rotation_deg,
                args.reader_duration_s)
    if any(value <= 0 or not np.isfinite(value) for value in positive) or args.warmup_frames < 0:
        parser.error("Dimensions, count, scale and thresholds must be positive; warmup must be nonnegative")
    if args.marker_id < 0 or not args.dictionary.startswith("DICT_") or not hasattr(cv2.aruco, args.dictionary):
        parser.error("Invalid marker ID or unknown cv2.aruco dictionary")
    if args.min_pass_fraction > 1 or args.frames < 2:
        parser.error("Pass fraction must be at most 1 and at least two frames are required")
    if not args.robot_frame or args.robot_frame.strip() != args.robot_frame:
        parser.error("Robot frame must be a nonempty exact frame_id, without surrounding whitespace")
    if args.reader_duration_s > 120:
        parser.error("Reader duration must not exceed 120 seconds")
    if args.robot_source in ("ssh", "local") and (not args.with_robot or args.robot_frame != "base"):
        parser.error("Direct measured O_T_EE requires --with-robot --robot-frame base")
    if args.ssh_host.startswith("-") or not args.remote_reader.startswith("/"):
        parser.error("SSH host must not begin with '-' and remote reader must be an absolute path")
    if args.robot_source == "local" and not Path(args.local_reader).is_absolute():
        parser.error("Local reader must be an absolute path")
    return args


def main(argv=None):
    args = parse_args(argv)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path(__file__).resolve().parents[1] / "tmp" / "d405-calibration" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    sample = {
        "schema_version": 1, "sample_id": timestamp, "created_utc": timestamp,
        "kind": "camera_marker_observation", "calibration_valid": False,
        "notice": "Not a camera-to-base calibration. A single planar marker can have ambiguous poses.",
        "camera_serial": args.serial, "marker_id": args.marker_id,
        "camera_frame": "color_optical", "camera_stream": "color",
        "marker_size_m": args.marker_size_m, "dictionary": args.dictionary,
        "corner_refinement": args.corner_refinement, "opencv_version": cv2.__version__,
        "T_base_ee": None, "T_camera_marker": None, "robot_frame": None,
        "transform_convention": "T_destination_source maps source coordinates to destination; translation in meters",
        "pose_method": "SDK pixel deprojection -> normalized rays -> IPPE_SQUARE with identity K and no distortion",
        "quality": {"observation_passed": False, "robot_pose_valid": False,
                    "ready_for_hand_eye": False},
        "thresholds": {"min_edge_px": args.min_edge_px, "max_undistorted_pixel_rms": args.max_rms_px,
                       "min_pass_fraction": args.min_pass_fraction,
                       "max_marker_translation_jitter_mm": args.max_marker_translation_jitter_mm,
                       "max_marker_rotation_jitter_deg": args.max_marker_rotation_jitter_deg,
                       "min_candidate_rms_gap_px": args.min_candidate_rms_gap_px,
                       "ambiguity_translation_mm": args.ambiguity_translation_mm,
                       "ambiguity_rotation_deg": args.ambiguity_rotation_deg},
        "errors": [], "frames": [],
    }
    robot = None
    pipeline = rs.pipeline()
    started = False
    images = []
    exit_code = 2
    try:
        if args.with_robot:
            try:
                if args.robot_source == "local":
                    robot = LocalRobotObserver(args)
                elif args.robot_source == "ssh":
                    robot = SSHRobotObserver(args)
                else:
                    robot = RobotObserver(args.robot_frame)
                robot.wait_for_history(args.robot_timeout_s)
            except Exception as exc:
                sample["errors"].append(f"Robot state reader unavailable: {exc}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
        if args.marker_id >= len(dictionary.bytesList):
            raise ValueError("Marker ID is outside the chosen dictionary")
        if hasattr(cv2.aruco, "ArucoDetector"):
            parameters = cv2.aruco.DetectorParameters()
            parameters.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_" + args.corner_refinement.upper())
            detector = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers
        else:
            parameters = cv2.aruco.DetectorParameters_create()
            parameters.cornerRefinementMethod = getattr(cv2.aruco, "CORNER_REFINE_" + args.corner_refinement.upper())
            detector = lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
        config = rs.config()
        if args.serial:
            config.enable_device(args.serial)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        profile = pipeline.start(config)
        started = True
        sample["camera_serial"] = profile.get_device().get_info(rs.camera_info.serial_number)
        sample["depth_scale_m"] = profile.get_device().first_depth_sensor().get_depth_scale()
        sample["stream_request"] = {"width": args.width, "height": args.height,
                                    "fps": args.fps, "color_format": "bgr8", "depth_format": "z16"}
        sample["warmup_frames"] = args.warmup_frames
        align = rs.align(rs.stream.color)
        for _ in range(args.warmup_frames):
            pipeline.wait_for_frames(timeout_ms=5000)
        capture_start = time.monotonic()
        for index in range(args.frames):
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            received = time.monotonic()
            aligned = align.process(frames)
            color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
            if not color or not depth:
                raise RuntimeError("Missing color or depth frame; check USB 3 connection and stream profiles")
            intr = color.profile.as_video_stream_profile().intrinsics
            sample["color_intrinsics"] = intrinsics_json(intr)
            image = np.asanyarray(color.get_data()).copy()
            report, annotated = detect_observation(image, depth, intr, args, detector)
            report.update(index=index, host_received_monotonic_s=received,
                          color=frame_metadata(color), depth=frame_metadata(depth))
            sample["frames"].append(report)
            images.append((image, annotated))
        capture_end = time.monotonic()
        selected_index = min(range(len(images)), key=lambda i: (
            not sample["frames"][i]["observation_passed"],
            sample["frames"][i].get("undistorted_pixel_rms", float("inf")),
        ))
        selected = sample["frames"][selected_index]
        sample.update(selected_frame_index=selected_index,
                      T_camera_marker=selected.get("T_camera_marker"),
                      planar_pose_candidates=selected["planar_pose_candidates"],
                      planar_ambiguity=selected.get("planar_ambiguity"),
                      center_depth_m=selected.get("center_depth_m"),
                      color_timestamp=selected["color"], depth_timestamp=selected["depth"])
        window_quality = observation_window_quality(sample["frames"], args)
        sample["quality"].update(window_quality)
        sample["errors"].extend(window_quality["errors"])
        sample["errors"].extend(selected["errors"])
        if robot is not None:
            robot_report = robot.evaluate(capture_start, capture_end, selected["host_received_monotonic_s"])
            sample["robot_observation"] = robot_report
            sample["quality"]["robot_pose_valid"] = robot_report["valid"]
            if robot_report["valid"]:
                paired = robot_report["selected_pose"]
                sample.update(T_base_ee=paired["T_base_ee"], robot_frame=paired["frame_id"],
                              robot_state_source=robot.source, robot_source_timestamp=paired["source_timestamp"])
                if "stamp" in paired:
                    sample["robot_stamp"] = paired["stamp"]
                if "F_T_EE" in paired:
                    sample.update(F_T_EE=paired["F_T_EE"], robot_mode=paired["robot_mode"],
                                  O_T_EE_column_major=paired["O_T_EE_column_major"],
                                  F_T_EE_column_major=paired["F_T_EE_column_major"])
            else:
                sample["errors"].extend(robot_report["errors"])
        if not sample["quality"]["robot_pose_valid"]:
            sample["errors"].append("Camera observation only: no valid paired robot pose; not a calibration sample")
        sample["quality"]["ready_for_hand_eye"] = (
            sample["quality"]["observation_passed"] and sample["quality"]["robot_pose_valid"]
        )
        exit_code = 0 if sample["quality"]["ready_for_hand_eye"] else 2
        for index, (image, annotated) in enumerate(images):
            for suffix, pixels in (("raw", image), ("annotated", annotated)):
                name = f"frame_{index:02d}_{suffix}.png"
                if not cv2.imwrite(str(output / name), pixels):
                    raise OSError(f"Could not save {name}")
                sample["frames"][index][f"{suffix}_image"] = name
        for suffix, pixels in zip(("raw", "annotated"), images[selected_index]):
            if not cv2.imwrite(str(output / f"{suffix}.png"), pixels):
                raise OSError(f"Could not save {suffix}.png")
    except (Exception, KeyboardInterrupt) as exc:
        exit_code = 2
        sample["quality"]["ready_for_hand_eye"] = False
        sample["errors"].append(f"Capture failed: {type(exc).__name__}: {exc}")
    finally:
        if started:
            try:
                pipeline.stop()
            except Exception as exc:
                sample["errors"].append(f"Camera shutdown error: {exc}")
        if robot is not None:
            try:
                robot.close()
            except Exception as exc:
                sample["errors"].append(f"Robot subscriber shutdown error: {exc}")
        (output / "sample.json").write_text(
            json.dumps(sample, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
    print(f"Saved observation: {output / 'sample.json'}")
    print("This is not a camera-to-base calibration.")
    for error in sample["errors"]:
        print(f"  {error}", file=sys.stderr)
    if exit_code == 0:
        print("Observation and stationary robot pose passed capture gates; multiple diverse poses and validation are still required.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
