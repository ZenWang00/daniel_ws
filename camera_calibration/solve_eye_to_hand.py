#!/usr/bin/env python3
"""Offline eye-to-hand calibration; this module never connects to hardware.

T_A_B maps coordinates from B to A. Each sample supplies measured G=T_base_ee
and PnP C=T_camera_marker. The unknown constants satisfy G Y = X C, where
X=T_base_camera and Y=T_ee_marker. OpenCV receives inverse(G), C and returns X
DIRECTLY, despite its eye-in-hand-oriented argument/output names.

Usage: python3 solve_eye_to_hand.py SESSION_DIR --output calibration.json
Directories are searched recursively for sample*.json; explicit files and
quoted glob expressions are also accepted. Output matrices remain candidates
unless both valid and calibrated are true. Even a valid result establishes
data consistency, not independently measured absolute accuracy.

Required sample keys: T_base_ee, T_camera_marker, camera_serial, marker_id,
marker_size_m, robot_frame. The expected robot frame defaults to fr3_link0;
use --robot-frame base when that exact frame has been verified at the source.
The frame is checked and preserved, never silently renamed. Translations are metres.
Optional camera_frame/camera_stream identifiers must match across all samples.
If any participating sample supplies F_T_EE, all must supply the same rigid
transform (absolute tolerance 1e-8 for translation and rotation matrix entries).
With no F_T_EE, legacy input is accepted but EE configuration is explicitly
unverified. robot_state_source is diagnostic and need not be identical.
Optional sample_id labels reports; explicit valid=false excludes an observation.
If quality is present, observation_passed, robot_pose_valid,
planar_ambiguity_resolved, and ready_for_hand_eye must all be true.
Unready captures are reported and excluded.
Capture-time image quality, actual marker size, rigid mounting, stationary
capture, matching intrinsics, and timestamp provenance must be verified by the
collector/operator. They cannot be established by these JSON matrices alone.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import glob
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Thresholds:
    min_samples: int = 8
    min_pose_rotation_deg: float = 2.0
    min_pose_translation_m: float = 0.005
    min_informative_rotation_deg: float = 10.0
    min_rotation_span_deg: float = 25.0
    min_rotation_axis_ratio: float = 0.15
    min_translation_system_ratio: float = 0.10
    max_pair_rotation_mismatch_p95_deg: float = 3.0
    max_translation_p95_m: float = 0.005
    max_rotation_p95_deg: float = 2.0
    max_translation_max_m: float = 0.010
    max_rotation_max_deg: float = 4.0
    max_loo_translation_p95_m: float = 0.008
    max_loo_rotation_p95_deg: float = 3.0
    max_loo_translation_max_m: float = 0.015
    max_loo_rotation_max_deg: float = 5.0
    max_method_translation_m: float = 0.005
    max_method_rotation_deg: float = 1.0

    def validate(self):
        if not isinstance(self.min_samples, int) or self.min_samples < 8:
            raise ValueError("min_samples must be an integer >= 8")
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("min_rotation_axis_ratio", "min_translation_system_ratio"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1")


METHODS = {
    name: getattr(cv2, "CALIB_HAND_EYE_" + name)
    for name in ("PARK", "HORAUD", "TSAI", "ANDREFF", "DANIILIDIS")
}


class ExcludedSample(ValueError):
    """A collector explicitly classified this capture as unsuitable."""


def rigid_transform(value, label="transform"):
    t = np.asarray(value, dtype=np.float64)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError(f"{label} must be a finite 4x4 matrix")
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError(f"{label} has an invalid homogeneous last row")
    r = t[:3, :3]
    if (not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(r) - 1) > 1e-5):
        raise ValueError(f"{label} rotation must be orthonormal with determinant +1")
    return t


def inverse(t):
    result = np.eye(4)
    result[:3, :3] = t[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ t[:3, 3]
    return result


def difference(a, b):
    """Origin distance (metres) and geodesic orientation difference (degrees)."""
    distance = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    angle = float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))
    return distance, angle


def mean_transform(transforms):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_matrix(np.stack([t[:3, :3] for t in transforms])).mean().as_matrix()
    result[:3, 3] = np.mean([t[:3, 3] for t in transforms], axis=0)
    return result


def residual_summary(rows):
    if not rows:
        return {"samples": [], "count": 0}
    xyz = np.array([r["translation_m"] for r in rows])
    angles = np.array([r["rotation_deg"] for r in rows])
    return {
        "count": len(rows), "samples": rows,
        "translation_m": {
            "rms": float(np.sqrt(np.mean(xyz ** 2))),
            "median": float(np.median(xyz)),
            "p95": float(np.percentile(xyz, 95)), "max": float(np.max(xyz)),
        },
        "rotation_deg": {
            "rms": float(np.sqrt(np.mean(angles ** 2))),
            "median": float(np.median(angles)),
            "p95": float(np.percentile(angles, 95)), "max": float(np.max(angles)),
        },
    }


def geometry(samples, limits, min_samples=None):
    rotations, angle_differences, blocks = [], [], []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            # A=G_j inverse(G_i), B=C_j inverse(C_i), with A X = X B.
            a = samples[j]["G"] @ inverse(samples[i]["G"])
            b = samples[j]["C"] @ inverse(samples[i]["C"])
            rot = Rotation.from_matrix(a[:3, :3]).as_rotvec()
            angle = float(np.degrees(np.linalg.norm(rot)))
            angle_b = float(np.degrees(Rotation.from_matrix(b[:3, :3]).magnitude()))
            rotations.append((angle, rot))
            angle_differences.append(abs(angle - angle_b))
            blocks.append(a[:3, :3] - np.eye(3))
    informative = [v / np.linalg.norm(v) for angle, v in rotations
                   if angle >= limits.min_informative_rotation_deg]
    axis_singular = np.zeros(3)
    if informative:
        values = np.linalg.svd(np.asarray(informative), compute_uv=False)
        axis_singular[:len(values)] = values
    axis_ratio = float(axis_singular[1] / axis_singular[0]) if axis_singular[0] > 1e-12 else 0.0
    translation_singular = np.linalg.svd(np.vstack(blocks), compute_uv=False) if blocks else np.zeros(3)
    translation_ratio = float(translation_singular[-1] / translation_singular[0]) if translation_singular[0] > 1e-12 else 0.0
    span = max((angle for angle, _ in rotations), default=0.0)
    mismatch = float(np.percentile(angle_differences, 95)) if angle_differences else None
    reasons = []
    if len(samples) < (limits.min_samples if min_samples is None else min_samples):
        reasons.append("too_few_distinct_valid_poses")
    if span < limits.min_rotation_span_deg:
        reasons.append("insufficient_rotation_span")
    if len(informative) < 2 or axis_ratio < limits.min_rotation_axis_ratio:
        reasons.append("parallel_or_insufficient_rotation_axes")
    if translation_ratio < limits.min_translation_system_ratio:
        reasons.append("ill_conditioned_translation_system")
    if mismatch is not None and mismatch > limits.max_pair_rotation_mismatch_p95_deg:
        reasons.append("robot_marker_relative_rotations_inconsistent")
    return {
        "valid": not reasons, "reasons": reasons, "distinct_pose_count": len(samples),
        "relative_pair_count": len(rotations), "rotation_span_deg": span,
        "informative_rotation_pair_count": len(informative),
        "rotation_axis_singular_values": axis_singular.tolist(),
        "rotation_axis_second_to_first_ratio": axis_ratio,
        "translation_system_singular_values": translation_singular.tolist(),
        "translation_system_smallest_to_largest_ratio": translation_ratio,
        "pair_rotation_angle_mismatch_p95_deg": mismatch,
    }


def solve_method(samples, method):
    gs = [inverse(s["G"]) for s in samples]
    cs = [s["C"] for s in samples]
    r, t = cv2.calibrateHandEye(
        [g[:3, :3] for g in gs], [g[:3, 3].reshape(3, 1) for g in gs],
        [c[:3, :3] for c in cs], [c[:3, 3].reshape(3, 1) for c in cs],
        method=METHODS[method],
    )
    x = np.eye(4)
    x[:3, :3], x[:3, 3] = r, np.asarray(t).reshape(3)
    x = rigid_transform(x, f"{method} solution")
    ys = [inverse(s["G"]) @ x @ s["C"] for s in samples]
    y = mean_transform(ys)
    rows = []
    for sample, yi in zip(samples, ys):
        distance, angle = difference(y, yi)
        rows.append({"sample_id": sample["id"], "translation_m": distance, "rotation_deg": angle})
    return x, y, residual_summary(rows)


def _residual_failures(summary, limits, prefix=""):
    if not summary["count"]:
        return [prefix + "no_validation_residuals"]
    names = (
        ("translation_m", "p95", f"max_{prefix}translation_p95_m"),
        ("rotation_deg", "p95", f"max_{prefix}rotation_p95_deg"),
        ("translation_m", "max", f"max_{prefix}translation_max_m"),
        ("rotation_deg", "max", f"max_{prefix}rotation_max_deg"),
    )
    return [prefix + unit + "_" + statistic + "_exceeded"
            for unit, statistic, attr in names
            if summary[unit][statistic] > getattr(limits, attr)]


def verify_ee_configuration(samples):
    provided = [s for s in samples if s["F_T_EE"] is not None]
    report = {
        "checked": False, "consistent": None, "status": "not_provided",
        "participating_sample_count": len(samples), "provided_sample_count": len(provided),
        "translation_component_atol_m": 1e-8,
        "rotation_matrix_component_atol": 1e-8, "relative_tolerance": 0.0,
        "F_T_EE": None, "reference_F_T_EE": None,
        "missing_sample_ids": [s["id"] for s in samples if s["F_T_EE"] is None],
        "mismatched_sample_ids": [],
    }
    if not provided:
        return report
    reference = provided[0]["F_T_EE"]
    report["reference_F_T_EE"] = reference.tolist()
    report["mismatched_sample_ids"] = [s["id"] for s in provided
        if (not np.allclose(s["F_T_EE"][:3, :3], reference[:3, :3], atol=1e-8, rtol=0)
            or not np.allclose(s["F_T_EE"][:3, 3], reference[:3, 3], atol=1e-8, rtol=0))]
    if report["missing_sample_ids"]:
        report.update(consistent=False, status="missing_in_some_samples")
    elif report["mismatched_sample_ids"]:
        report.update(checked=True, consistent=False, status="inconsistent")
    else:
        report.update(checked=True, consistent=True, status="verified_consistent", F_T_EE=reference.tolist())
    return report


def solve_samples(raw_samples, limits=None, methods=("PARK", "HORAUD"), robot_frame="fr3_link0"):
    limits = limits or Thresholds()
    limits.validate()
    if not isinstance(robot_frame, str) or not robot_frame.strip():
        raise ValueError("robot_frame must name the verified robot base frame")
    methods = tuple(dict.fromkeys(methods))
    if len(methods) < 2 or any(m not in METHODS for m in methods):
        raise ValueError("Request at least two distinct supported hand-eye methods")
    result = {
        "schema_version": 1, "valid": False, "calibrated": False,
        "transform_convention": "T_A_B maps coordinates from B to A; translations in metres",
        "T_base_camera": None, "T_ee_marker": None,
        "expected_robot_frame": robot_frame,
        "thresholds": asdict(limits), "input_count": len(raw_samples),
        "reasons": [], "excluded_samples": [], "method_results": {},
        "scope": "Offline matrix consistency only; capture quality and independent physical accuracy must be checked separately.",
    }
    parsed, metadata = [], None
    for index, raw in enumerate(raw_samples):
        label = str(raw.get("sample_id", raw.get("_source", index))) if isinstance(raw, dict) else str(index)
        try:
            if not isinstance(raw, dict):
                raise ValueError("sample must be a JSON object")
            if raw.get("valid") is False:
                raise ExcludedSample("sample explicitly marked valid=false")
            if "quality" in raw:
                quality = raw["quality"]
                if not isinstance(quality, dict):
                    raise ValueError("quality must be a JSON object")
                unready = [name for name in ("observation_passed", "robot_pose_valid",
                                             "planar_ambiguity_resolved", "ready_for_hand_eye")
                           if quality.get(name) is not True]
                if unready:
                    raise ExcludedSample("capture quality not ready: " + ", ".join(unready))
            serial, marker_id, size, frame = (raw[k] for k in ("camera_serial", "marker_id", "marker_size_m", "robot_frame"))
            if not isinstance(serial, str) or not serial.strip():
                raise ValueError("camera_serial must be a nonempty string")
            if not isinstance(marker_id, int) or isinstance(marker_id, bool) or marker_id < 0:
                raise ValueError("marker_id must be a nonnegative integer")
            if isinstance(size, bool) or not isinstance(size, (float, int)) or not np.isfinite(size) or size <= 0:
                raise ValueError("marker_size_m must be finite and positive")
            if frame != robot_frame:
                raise ValueError(f"robot_frame must match the verified expected frame {robot_frame!r}; received {frame!r}")
            for name in ("camera_frame", "camera_stream"):
                if name in raw and (not isinstance(raw[name], str) or not raw[name].strip()):
                    raise ValueError(f"{name} must be a nonempty string when supplied")
            current = {"camera_serial": serial, "marker_id": marker_id,
                       "marker_size_m": float(size), "robot_frame": frame,
                       "camera_frame": raw.get("camera_frame"), "camera_stream": raw.get("camera_stream")}
            if metadata is None:
                metadata = current
            elif (any(current[k] != metadata[k] for k in ("camera_serial", "marker_id", "robot_frame", "camera_frame", "camera_stream"))
                  or abs(current["marker_size_m"] - metadata["marker_size_m"]) > 1e-9):
                result["reasons"].append("mixed_camera_stream_marker_size_or_frames")
                raise ValueError("metadata differs from other samples; entire calibration is rejected")
            f_t_ee = None if raw.get("F_T_EE") is None else rigid_transform(raw["F_T_EE"], "F_T_EE")
            parsed.append({"id": label, "G": rigid_transform(raw["T_base_ee"], "T_base_ee"),
                           "C": rigid_transform(raw["T_camera_marker"], "T_camera_marker"),
                           "F_T_EE": f_t_ee,
                           "robot_state_source": raw.get("robot_state_source", raw.get("robot_source"))})
        except (KeyError, TypeError, ValueError) as exc:
            result["excluded_samples"].append({"sample_id": label, "reason": str(exc)})
            # Malformed input must not be silently removed to make a calibration pass.
            if not isinstance(exc, ExcludedSample):
                result["reasons"].append("invalid_sample_input")
    result["metadata"] = metadata
    result["robot_frame"] = metadata["robot_frame"] if metadata else None
    result["camera_frame"] = metadata["camera_frame"] if metadata else None
    # Check all participants, including near-duplicate poses omitted from fitting.
    ee_check = verify_ee_configuration(parsed)
    result["ee_configuration_check"] = ee_check
    result["F_T_EE"] = ee_check["F_T_EE"]
    if ee_check["status"] == "missing_in_some_samples":
        result["reasons"].append("F_T_EE_missing_in_some_samples")
    elif ee_check["status"] == "inconsistent":
        result["reasons"].append("F_T_EE_changed_between_samples")
    source_keys = sorted({json.dumps(s["robot_state_source"], sort_keys=True) for s in parsed})
    result["robot_state_sources"] = [json.loads(key) for key in source_keys]
    result["mixed_robot_state_sources"] = len(source_keys) > 1
    distinct = []
    for sample in parsed:
        duplicate = next((s for s in distinct
                          if difference(s["G"], sample["G"])[0] < limits.min_pose_translation_m
                          and difference(s["G"], sample["G"])[1] < limits.min_pose_rotation_deg), None)
        if duplicate is not None:
            result["excluded_samples"].append({"sample_id": sample["id"],
                "reason": f"near-duplicate robot pose of {duplicate['id']}; omitted from fit but included in residual validation"})
        else:
            distinct.append(sample)
    result["valid_sample_count"] = len(parsed)
    result["used_sample_ids"] = [s["id"] for s in distinct]
    result["geometry"] = geometry(distinct, limits)
    result["reasons"].extend(result["geometry"]["reasons"])
    if result["reasons"]:
        result["reasons"] = list(dict.fromkeys(result["reasons"]))
        return result

    solutions = {}
    for method in methods:
        try:
            x, y, residuals = solve_method(distinct, method)
            failures = _residual_failures(residuals, limits)
            solutions[method] = (x, y, residuals)
            result["method_results"][method] = {"finite": True, "residual_gate_passed": not failures,
                "T_base_camera": x.tolist(), "T_ee_marker": y.tolist(), "residuals": residuals,
                "reasons": failures}
            if failures:
                result["reasons"].append(f"{method}_fit_residuals_exceeded")
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            result["method_results"][method] = {"finite": False, "error": str(exc)}
            result["reasons"].append(f"{method}_solver_failed")
    if methods[0] not in solutions or len(solutions) < 2:
        result["reasons"].append("insufficient_successful_independent_methods")
        return result
    primary = methods[0]
    x, y, residuals = solutions[primary]
    # Repeated poses do not improve geometric observability, but their camera
    # observations must still agree. Otherwise deduplication could hide a slip.
    observation_rows = []
    for sample in parsed:
        yi = inverse(sample["G"]) @ x @ sample["C"]
        distance, angle = difference(y, yi)
        observation_rows.append({"sample_id": sample["id"], "translation_m": distance, "rotation_deg": angle})
    observation_residuals = residual_summary(observation_rows)
    result["reasons"].extend(_residual_failures(observation_residuals, limits))
    result.update({"primary_method": primary, "T_base_camera": x.tolist(),
                   "T_ee_marker": y.tolist(), "fit_residuals": residuals,
                   "residuals": observation_residuals})
    comparisons = []
    for i, a in enumerate(solutions):
        for b in list(solutions)[i + 1:]:
            distance, angle = difference(solutions[a][0], solutions[b][0])
            comparisons.append({"methods": [a, b], "translation_m": distance, "rotation_deg": angle})
            if distance > limits.max_method_translation_m or angle > limits.max_method_rotation_deg:
                result["reasons"].append("independent_methods_disagree")
    result["method_comparisons"] = comparisons

    # Each held-out pose is excluded from both X and Y estimation. Geometry is
    # rechecked so one uniquely tilted pose cannot hide an otherwise singular set.
    held_out, fold_errors = [], []
    for index, sample in enumerate(distinct):
        training = distinct[:index] + distinct[index + 1:]
        train_geometry = geometry(training, limits, min_samples=3)
        if not train_geometry["valid"]:
            fold_errors.append({"sample_id": sample["id"], "reasons": train_geometry["reasons"]})
            continue
        try:
            x_train, y_train, _ = solve_method(training, primary)
            y_observed = inverse(sample["G"]) @ x_train @ sample["C"]
            distance, angle = difference(y_train, y_observed)
            held_out.append({"sample_id": sample["id"], "translation_m": distance, "rotation_deg": angle})
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            fold_errors.append({"sample_id": sample["id"], "reasons": [str(exc)]})
    loo = residual_summary(held_out)
    loo["failed_folds"] = fold_errors
    result["leave_one_out"] = loo
    if fold_errors:
        result["reasons"].append("leave_one_out_geometry_or_solver_failed")
    result["reasons"].extend(_residual_failures(loo, limits, prefix="loo_"))
    result["reasons"] = list(dict.fromkeys(result["reasons"]))
    result["valid"] = result["calibrated"] = not result["reasons"]
    return result


def load_samples(paths):
    files = []
    for expression in paths:
        matches = glob.glob(expression, recursive=True)
        if not matches:
            raise ValueError(f"input did not match any path: {expression}")
        for match in matches:
            path = Path(match)
            files.extend(sorted(path.rglob("sample*.json")) if path.is_dir() else [path])
    files = sorted(set(p.resolve() for p in files))
    if not files:
        raise ValueError("no sample*.json files found")
    records = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            sample = json.load(stream)
        if not isinstance(sample, dict):
            raise ValueError(f"{path}: sample must be a JSON object")
        sample["_source"] = str(path)
        records.append(sample)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="sample JSON files, quoted globs, or session directories")
    parser.add_argument("--output", type=Path, help="write the JSON report here (also prints it)")
    parser.add_argument("--robot-frame", default="fr3_link0", help="verified robot base frame; matched exactly and preserved")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=["PARK", "HORAUD"])
    defaults = Thresholds()
    for field in fields(Thresholds):
        value = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    try:
        limits = Thresholds(**{field.name: getattr(args, field.name) for field in fields(Thresholds)})
        report = solve_samples(load_samples(args.paths), limits, args.methods, args.robot_frame)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        report = {"valid": False, "calibrated": False, "reasons": [str(exc)],
                  "T_base_camera": None, "T_ee_marker": None}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
