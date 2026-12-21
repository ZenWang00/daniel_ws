#!/usr/bin/env python3
"""Offline N-pose reference estimate in the portable mount04 JSON format.

The session UI owns publication of calibration.json. This module writes one
immutable report directory and returns a complete export; it never opens a
camera, connects to a robot, or promotes physical validation status.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import joint_reprojection_diagnostic as diagnostic
import solve_eye_to_hand as matrix


SETTINGS = dict(max_nfev=300, jitter_starts=4, branch_starts=16, seed=7291)


def write_json(path, payload):
    """Create one report without replacing a previous result or emitting NaN."""
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_fit_observation(path, raw, filtered_path):
    """Keep raw evidence intact and explicitly select capture-passed frames.

The historical loader intentionally requires corners in every supplied frame.
Supply it a documented derived input instead of changing its old semantics.
"""
    frames = raw.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError(f"{path}: at least two captured frames are required")
    selected = [i for i, frame in enumerate(frames)
                if isinstance(frame, dict) and frame.get("observation_passed") is True]
    if len(selected) < 2:
        raise ValueError(f"{path}: at least two capture-passed frames are required")
    derived = copy.deepcopy(raw)
    derived["frames"] = [dict(frames[i], index=frames[i].get("index", i)) for i in selected]
    derived["fit_source"] = {
        "sample_sha256": sha256(path), "source_frame_positions": selected,
        "selection": "observation_passed=true at capture; no residual-based filtering",
    }
    write_json(filtered_path, derived)
    observation = diagnostic.load_observation(filtered_path, float(raw["marker_size_m"]), "base")
    observation.update(path=str(path), sha256=sha256(path))
    selection = {
        "source_sample": str(path), "source_sha256": observation["sha256"],
        "captured_frame_count": len(frames), "used_frame_count": len(selected),
        "used_frame_positions": selected, "used_frame_indices": observation["frame_indices"],
        "rejected_frame_positions": [i for i in range(len(frames)) if i not in selected],
        "fit_input": str(filtered_path.name), "fit_input_sha256": sha256(filtered_path),
    }
    return observation, selection


def _solve(sample_paths, metadata, output):
    session_id = metadata.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_metadata.session_id must be a nonempty string")
    session_root = Path(metadata["session_root"]).resolve(strict=True)
    paths = [Path(p).resolve(strict=True) for p in sample_paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate sample paths are not independent poses")
    if len(paths) < 4:
        raise ValueError("At least four distinct valid poses are required")
    for path in paths:
        if not path.is_file() or not path.is_relative_to(session_root):
            raise ValueError("Every input sample must be a file inside this session")
    raw = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(not isinstance(sample, dict) for sample in raw):
        raise ValueError("Each sample must be a JSON object")
    limits = matrix.Thresholds()
    formal = matrix.solve_samples(raw, limits, robot_frame="base")
    write_json(output / "formal_validation.json", formal)
    if formal["excluded_samples"] or formal["valid_sample_count"] != len(raw):
        raise ValueError("Samples are unready, invalid, or near-duplicate: " +
                         json.dumps(formal["excluded_samples"], ensure_ascii=False))
    fit_dir = output / "fit_inputs"
    fit_dir.mkdir()
    observations, selections = [], []
    for index, (path, sample) in enumerate(zip(paths, raw), 1):
        observation, selection = load_fit_observation(path, sample, fit_dir / f"pose_{index:03d}.json")
        selections.append(selection)
        observations.append(observation)
    write_json(output / "frame_selection.json", {"selection": "capture gates only", "samples": selections})
    ee = diagnostic.check_inputs(observations, [])
    if ee["status"] != "verified_consistent":
        raise ValueError("All samples must provide the same measured F_T_EE")
    sample = raw[0]
    if sample.get("camera_frame") != "color_optical" or sample.get("camera_stream") != "color":
        raise ValueError("Expected color_optical observations from the color stream")
    candidate_geometry = matrix.geometry(observations, limits, min_samples=4)
    write_json(output / "candidate_geometry.json", candidate_geometry)
    if not candidate_geometry["valid"]:
        raise ValueError("Pose geometry is insufficient: " + ", ".join(candidate_geometry["reasons"]))

    all_fit = diagnostic.run_diagnostic(observations, [], **SETTINGS)
    write_json(output / "joint_fit.json", all_fit)
    joint = all_fit["diagnostic_methods"]["joint_reprojection"]
    x = matrix.rigid_transform(joint["T_base_camera"])
    y = matrix.rigid_transform(joint["T_ee_marker"])
    if not joint["training"]["all_corners_positive_depth"]:
        raise ValueError("Fitted training corners are not all in front of the camera")
    rows = []
    for observation in observations:
        distance, angle = matrix.difference(observation["G"] @ y, x @ observation["C"])
        rows.append(dict(sample_id=observation["id"], translation_m=distance, rotation_deg=angle))
    residuals = matrix.residual_summary(rows)
    methods = {}
    for name in ("PARK", "HORAUD"):
        fit = all_fit["diagnostic_methods"]["matrix_" + name]
        methods[name] = {
            "T_base_camera": fit["T_base_camera"], "T_ee_marker": fit["T_ee_marker"],
            "residuals": fit["matrix_residual"],
            "residual_failures": matrix._residual_failures(fit["matrix_residual"], limits),
            "training_corner_rms_px": fit["training"]["mean_ray_corner_rms_px"],
        }
    distance, angle = matrix.difference(np.asarray(methods["PARK"]["T_base_camera"]),
                                        np.asarray(methods["HORAUD"]["T_base_camera"]))
    comparison = dict(translation_m=distance, rotation_deg=angle,
                      meets_method_comparison_limits=(distance <= limits.max_method_translation_m
                                                     and angle <= limits.max_method_rotation_deg))
    folds = []
    for index, heldout in enumerate(observations):
        training = observations[:index] + observations[index + 1:]
        geometry = matrix.geometry(training, limits, min_samples=3)
        row = dict(held_out_pose=f"pose_{index + 1:03d}", sample_id=heldout["id"],
                   training_geometry=geometry)
        try:
            fold = diagnostic.run_diagnostic(training, [heldout], **SETTINGS)
            fold["training_geometry_screen"] = geometry
            fold["interpretation"] = "Descriptive sensitivity only; invalid geometry is not waived"
            fit = fold["diagnostic_methods"]["joint_reprojection"]
            change = matrix.difference(x, np.asarray(fit["T_base_camera"]))
            row.update(mean_corner_rms_px=fit["holdout"]["mean_ray_corner_rms_px"],
                       all_frames_corner_rms_px=fit["holdout"]["all_frames_corner_rms_px"],
                       all_corners_positive_depth=fit["holdout"]["all_corners_positive_depth"],
                       camera_change_from_all_data_m=change[0], camera_change_from_all_data_deg=change[1],
                       T_base_camera=fit["T_base_camera"],
                       held_out_pose_disagreement=fit["holdout"]["samples"][0])
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
            # A failed sensitivity fold does not select a different full-data fit.
            # No fabricated zero/NaN is used when a diagnostic is unavailable.
            row.update(error=str(exc), mean_corner_rms_px=None,
                       all_frames_corner_rms_px=None, all_corners_positive_depth=False)
            fold = dict(valid=False, calibrated=False, diagnostic_completed=False,
                        error=str(exc), training_geometry_screen=geometry)
        write_json(output / f"leave_one_out_pose_{index + 1:03d}.json", fold)
        folds.append(row)
    completed = all(fold["mean_corner_rms_px"] is not None for fold in folds)
    pooled = float(np.sqrt(np.mean([f["mean_corner_rms_px"] ** 2 for f in folds]))) if completed else None
    loo_passed = completed and all(f["training_geometry"]["valid"] for f in folds)
    write_json(output / "leave_one_out_summary.json", {
        "kind": "leave_one_pose_out_cross_validation_not_independent_new_capture",
        "pooled_mean_corner_rms_px": pooled, "folds": folds,
        "all_training_geometry_screens_passed": loo_passed,
    })
    count, size = len(paths), float(sample["marker_size_m"])
    records = [{"sha256": sha256(path), "capture_gates_passed": True,
                "source_session_path": str(path.relative_to(session_root))} for path in paths]
    source_files = [Path(__file__), Path(diagnostic.__file__), Path(matrix.__file__)]
    calibration = {
        "schema_version": 1, "baseline_id": f"d405-franka-{session_id}-{count}poses-provisional",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "provisional_session_estimate",
        "valid": False, "calibrated": False, "calibration_valid": False,
        "independent_validation_passed": False, "physical_accuracy_verified": False,
        "robot_configuration_updated": False,
        "notice": "Provisional estimate. Formal consistency results are reported separately; no independent physical accuracy verification.",
        "translation_unit": "m",
        "transform_convention": "T_destination_source; p_base = R_base_camera @ p_color_optical + t_base_camera",
        "frames": {"base": "base", "camera": "color_optical", "end_effector": "libfranka_EE",
                   "marker": f"aruco_{sample['dictionary'].removeprefix('DICT_').lower()}_id{sample['marker_id']}"},
        "camera": {"serial": sample["camera_serial"], "stream": "color", "intrinsics": sample["color_intrinsics"]},
        "marker": {"dictionary": sample["dictionary"], "id": sample["marker_id"],
                   "measured_black_edge_m": size, "mount_epoch": session_id},
        "T_base_camera": x.tolist(), "T_camera_base": matrix.inverse(x).tolist(),
        "T_ee_marker": y.tolist(), "F_T_EE": sample["F_T_EE"],
        "camera_origin_in_base_m": x[:3, 3].tolist(),
        "camera_orientation_in_base_quaternion_xyzw": Rotation.from_matrix(x[:3, :3]).as_quat().tolist(),
        "method": {
            "name": f"fixed_{size * 1000:g}mm_joint_corner_reprojection_all_{count}_poses",
            "objective": "Equal weight per pose/corner, capture-passed-frame mean SDK normalized rays, unit-K projection; fx/fy weighted ideal undistorted pixel residuals; linear least squares",
            "settings": dict(SETTINGS),
            "selection": f"Training cost only; all {count} accepted poses retained; capture-passed frames only; fixed factory intrinsics and {size * 1000:g} mm marker",
        },
        "dataset": {"sample_count": count, "frame_count": sum(len(r["frames"]) for r in raw), "samples": records},
        "validation": {
            "formal_solver_reasons": formal["reasons"], "formal_geometry": formal["geometry"],
            "formal_thresholds_unchanged": True,
            "training_mean_corner_rms_px": joint["training"]["mean_ray_corner_rms_px"],
            "training_all_frames_corner_rms_px": joint["training"]["all_frames_corner_rms_px"],
            "joint_matrix_residuals": residuals,
            "joint_matrix_residual_failures": matrix._residual_failures(residuals, limits),
            "matrix_methods": methods, "matrix_method_comparison": comparison,
            "leave_one_out_pooled_rms_px": pooled, "leave_one_out_geometry_passed": loo_passed,
            "independent_holdout_count": 0,
            "interpretation": "Image residuals and cross-validation sensitivity are not absolute physical accuracy or confidence bounds. A null leave-one-out RMS means a fold could not be computed; see the sensitivity report.",
        },
        "source_hashes": {path.name: sha256(path) for path in source_files},
    }
    source_path = output / "calibration.source.json"
    write_json(source_path, calibration)
    calibration["provenance"] = {
        "source_calibration_sha256": sha256(source_path),
        "source_session": session_id,
        "supporting_data_location": str(output.relative_to(session_root)) if output.is_relative_to(session_root) else str(output),
    }
    write_json(output / "calibration.json", calibration)
    return calibration


def solve_provisional_session(sample_paths, session_metadata, output_dir):
    """Write one immutable revision and return its mount04-compatible export.

    Rejected inputs and numerical failures raise an exception after error.json
    is written. Existing output directories are never reused. No previously
    published session calibration is modified, even if this solve fails.
    """
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        return _solve(list(sample_paths), session_metadata, output)
    except Exception as exc:
        write_json(output / "error.json", {"valid": False, "calibrated": False,
                   "error_type": type(exc).__name__, "error": str(exc)})
        raise


def solve_saved_session(session_dir):
    """Recompute exactly the manifest's accepted samples and publish on success.

    This is an offline entry point. Never recursively discover sample JSONs:
    immutable reports contain derived inputs, which are not independent poses.
    """
    root = Path(session_dir).resolve(strict=True)
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
    output = root / "reports" / ("offline_" + suffix)
    manifest_path = root / "session.json"
    try:
        original_manifest = manifest_path.read_bytes()
        manifest = json.loads(original_manifest)
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("samples"), list):
            raise ValueError("Expected a version 1 live-calibration session manifest")
        paths = []
        for record in manifest["samples"]:
            if not isinstance(record, dict) or record.get("capture_gates_passed") is not True:
                raise ValueError("The session manifest contains an unaccepted sample")
            relative = Path(record["source_session_path"])
            path = (root / relative).resolve(strict=True)
            if relative.is_absolute() or not path.is_relative_to(root):
                raise ValueError("Manifest sample paths must stay inside the session")
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Sample hash does not match the session manifest: {relative}")
            paths.append(path)
        result = solve_provisional_session(paths, {"session_id": manifest["session_id"],
                    "session_root": str(root)}, output)
        if manifest_path.read_bytes() != original_manifest:
            raise ValueError("Session changed while solving; result saved as a report but not published")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                             prefix=".calibration-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(root / "calibration.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return result
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        # The core already records failures after creating its own directory.
        if not (output / "error.json").exists():
            write_json(output / "error.json", {"valid": False, "calibrated": False,
                       "error_type": type(exc).__name__, "error": str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*", type=Path, help="Explicit accepted sample.json files")
    parser.add_argument("--session", type=Path, help="Offline: verify a saved session manifest, solve, and publish its calibration.json")
    parser.add_argument("--session-root", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--output", type=Path, help="New immutable report directory (explicit sample mode)")
    args = parser.parse_args(argv)
    if args.session:
        if args.samples or args.session_root or args.session_id or args.output:
            parser.error("--session cannot be combined with explicit sample options")
    elif not args.samples or not args.session_root or not args.session_id or not args.output:
        parser.error("Provide --session, or explicit samples with --session-root, --session-id and --output")
    try:
        if args.session:
            result = solve_saved_session(args.session)
            destination = args.session / "calibration.json"
        else:
            result = solve_provisional_session(args.samples, {"session_id": args.session_id,
                        "session_root": str(args.session_root)}, args.output)
            destination = args.output / "calibration.json"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as exc:
        print(f"Provisional solve failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved provisional calibration: {destination} ({result['dataset']['sample_count']} poses)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
