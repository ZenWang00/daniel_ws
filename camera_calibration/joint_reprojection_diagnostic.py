#!/usr/bin/env python3
"""Offline exploration only: joint corner reprojection is NOT a calibration release.

T_A_B maps B to A. Fit X=T_base_camera and Y=T_ee_marker using
C_i=inverse(X) G_i Y and the mean SDK-normalized corner rays of ALL frames.
Only rs.intrinsics and SDK pixel deprojection are used; no hardware is opened.
Training and holdout files must be explicit, disjoint files. Holdout observations
never enter initialization, optimization, or best-start selection.

Every report has valid=false and calibrated=false. Diagnostic matrices must NOT
be used for robot motion. A successful exit means the diagnostic ran, not that
calibration succeeded. Existing production solver thresholds are not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import scipy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from solve_eye_to_hand import difference, inverse, rigid_transform, solve_method, verify_ee_configuration

NOTICE = "DIAGNOSTIC ONLY. Matrices are not approved calibration and MUST NOT be used for robot motion."
REQUIRED_QUALITY = ("observation_passed", "robot_pose_valid", "planar_ambiguity_resolved", "ready_for_hand_eye")


def object_points(size):
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def load_observation(path, marker_size_m=0.040, robot_frame="base"):
    path = Path(path).resolve(strict=True)
    payload = path.read_bytes()
    raw = json.loads(payload)
    if any(raw.get("quality", {}).get(k) is not True for k in REQUIRED_QUALITY):
        raise ValueError(f"{path}: capture quality is not ready")
    if raw.get("robot_frame") != robot_frame:
        raise ValueError(f"{path}: expected verified robot frame {robot_frame!r}")
    if abs(float(raw["marker_size_m"]) - marker_size_m) > 1e-9:
        raise ValueError(f"{path}: marker size differs from fixed {marker_size_m} m")
    d = raw["color_intrinsics"]
    if d["fx"] <= 0 or d["fy"] <= 0 or not np.isfinite([d[k] for k in ("fx", "fy", "ppx", "ppy")]).all():
        raise ValueError(f"{path}: invalid intrinsics")
    intr = rs.intrinsics()
    for k in ("width", "height", "fx", "fy", "ppx", "ppy"):
        setattr(intr, k, d[k])
    intr.model = getattr(rs.distortion, d["distortion_model"].split(".")[-1])
    intr.coeffs = d["coeffs"]
    frames = raw["frames"]
    if len(frames) < 2:
        raise ValueError(f"{path}: at least two raw frames are required")
    rays = []
    for frame in frames:
        corners = np.asarray(frame["corners_px"], dtype=float)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError(f"{path}: every frame must contain four finite ordered corners; none are silently dropped")
        q = np.array([rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.) for x, y in corners])
        if not np.isfinite(q).all() or np.any(q[:, 2] <= 0):
            raise ValueError(f"{path}: invalid SDK deprojection")
        rays.append(q[:, :2] / q[:, 2, None])
    points = object_points(marker_size_m)
    selected = rigid_transform(raw["T_camera_marker"])
    if np.any((points @ selected[:3, :3].T + selected[:3, 3])[:, 2] <= 0):
        raise ValueError(f"{path}: selected PnP has nonpositive corner depth")
    candidates = []
    for c in sorted(raw.get("planar_pose_candidates", []), key=lambda c: c["undistorted_pixel_rms"]):
        t = rigid_transform(c["T_camera_marker"])
        if c.get("positive_depth") and np.all((points @ t[:3, :3].T + t[:3, 3])[:, 2] > 0):
            candidates.append(t)
    metadata = {k: raw.get(k) for k in ("camera_serial", "dictionary", "marker_id", "marker_size_m",
                "robot_frame", "camera_frame", "camera_stream", "corner_refinement")}
    metadata["color_intrinsics"] = d
    return {"id": str(raw.get("sample_id", path)), "path": str(path),
            "sha256": hashlib.sha256(payload).hexdigest(), "metadata": metadata,
            "G": rigid_transform(raw["T_base_ee"]), "C": selected,
            "F_T_EE": None if raw.get("F_T_EE") is None else rigid_transform(raw["F_T_EE"]),
            "candidates": candidates or [selected], "rays": np.array(rays),
            "mean_rays": np.mean(rays, axis=0), "focal": np.array([d["fx"], d["fy"]]),
            "frame_indices": [f.get("index", i) for i, f in enumerate(frames)]}


def check_inputs(training, holdout):
    if len(training) < 3:
        raise ValueError("At least three distinct training observations are required for this diagnostic")
    all_obs = training + holdout
    for field in ("path", "id", "sha256"):
        values = [o[field] for o in all_obs]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate or train/holdout-overlapping {field}")
    if any(o["metadata"] != training[0]["metadata"] for o in all_obs):
        raise ValueError("Camera, marker, stream, intrinsics, frame, or corner method changed")
    ee = verify_ee_configuration(all_obs)
    if ee["status"] in ("missing_in_some_samples", "inconsistent"):
        raise ValueError("F_T_EE is changed or missing in some observations")
    return ee


def pack(x, y):
    return np.r_[Rotation.from_matrix(x[:3, :3]).as_rotvec(), x[:3, 3],
                 Rotation.from_matrix(y[:3, :3]).as_rotvec(), y[:3, 3]]


def unpack(z):
    result = []
    for j in (0, 6):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_rotvec(z[j:j + 3]).as_matrix()
        t[:3, 3] = z[j + 3:j + 6]
        result.append(t)
    return result


def predict(z, observation, points):
    x, y = unpack(z)
    c = inverse(x) @ observation["G"] @ y
    camera = points @ c[:3, :3].T + c[:3, 3]
    # A floor keeps evaluations finite; it does NOT authorize negative-depth fits.
    # All candidate fits are independently rejected if any training depth <= 0.
    return camera[:, :2] / np.maximum(camera[:, 2, None], 1e-6), camera[:, 2], c


def residual(z, observations, points):
    return np.concatenate([((predict(z, o, points)[0] - o["mean_rays"]) * o["focal"]).ravel()
                           for o in observations])


def evaluate(z, observations, points):
    rows, all_sq, raw_sq, depths = [], [], [], []
    for o in observations:
        prediction, depth, c = predict(z, o, points)
        sq = np.sum(((prediction - o["mean_rays"]) * o["focal"]) ** 2, axis=1)
        frame_sq = np.sum(((prediction - o["rays"]) * o["focal"]) ** 2, axis=2)
        dt, dr = difference(o["C"], c)
        rows.append({"sample_id": o["id"], "path": o["path"], "frame_count": len(o["rays"]),
                     "mean_ray_corner_rms_px": float(np.sqrt(np.mean(sq))),
                     "per_frame_corner_rms_px": [{"index": idx, "rms_px": float(np.sqrt(np.mean(v)))}
                                                 for idx, v in zip(o["frame_indices"], frame_sq)],
                     "C_vs_independent_PnP_translation_m": dt, "C_vs_independent_PnP_rotation_deg": dr,
                     "all_corners_positive_depth": bool(np.all(depth > 0)),
                     "min_corner_depth_m": float(depth.min())})
        all_sq.extend(sq); raw_sq.extend(frame_sq.ravel()); depths.extend(depth)
    return {"sample_count": len(observations), "samples": rows,
            "mean_ray_corner_rms_px": float(np.sqrt(np.mean(all_sq))) if all_sq else None,
            "all_frames_corner_rms_px": float(np.sqrt(np.mean(raw_sq))) if raw_sq else None,
            "all_corners_positive_depth": bool(depths and np.min(depths) > 0),
            "min_corner_depth_m": float(np.min(depths)) if depths else None}


def transform_change(a, b):
    dt, dr = difference(a, b)
    return {"translation_m": dt, "rotation_deg": dr}


def local_jacobian(z, observations, points):
    """Use fixed local coordinates, independent of equivalent rotvec branches.

    Perturb each orientation by R_new=Exp(dr) R while keeping its origin fixed;
    perturb translation in that transform's destination coordinates. These are
    local pose coordinates, not a claim of coordinate-invariant conditioning.
    """
    base = unpack(z)
    columns = []
    for j in range(12):
        slot, component = divmod(j, 6)
        step = 1e-6 if component < 3 else 1e-7
        sides = []
        for sign in (1., -1.):
            ts = [t.copy() for t in base]
            if component < 3:
                dr = np.zeros(3); dr[component] = sign * step
                ts[slot][:3, :3] = Rotation.from_rotvec(dr).as_matrix() @ ts[slot][:3, :3]
            else:
                ts[slot][component - 3, 3] += sign * step
            sides.append(residual(pack(*ts), observations, points))
        columns.append((sides[0] - sides[1]) / (2 * step))
    return np.column_stack(columns)


def run_diagnostic(training, holdout, *, max_nfev=300, jitter_starts=4, branch_starts=8, seed=7291):
    ee = check_inputs(training, holdout)
    if not 1 <= max_nfev <= 1000 or not 0 <= jitter_starts <= 8 or not 0 <= branch_starts <= 16:
        raise ValueError("Bounded limits: nfev 1..1000, jitter starts 0..8, branch starts 0..16")
    points = object_points(training[0]["metadata"]["marker_size_m"])
    report = {"schema_version": 1, "valid": False, "calibrated": False,
              "diagnostic_completed": False, "notice": NOTICE, "ee_configuration_check": ee,
              "transform_convention": "T_A_B maps B to A; translation metres; X=T_base_camera, Y=T_ee_marker",
              "objective": "Equal weight per pose/corner, all-frame mean SDK normalized rays, unit-K projection; fx/fy weighted ideal undistorted pixel residuals; linear least squares",
              "limitations": ["Only distinct robot poses add geometry; repeated frames are not independent poses.",
                              "Low training residual and local Jacobian rank do not establish physical accuracy.",
                              "Finite multi-start search cannot establish global uniqueness.",
                              "Holdout data are used only for input compatibility and final evaluation, never optimization or selection.",
                              "Positive depth alone does not establish physical plausibility."],
              "settings": {"max_nfev": max_nfev, "jitter_starts": jitter_starts, "branch_starts": branch_starts,
                           "seed": seed, "jitter_rotation_std_rad": .07, "jitter_translation_std_m": .02},
              "software": {"numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
                           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              "inputs": {label: [{k: o[k] for k in ("path", "id", "sha256")} for o in obs]
                         for label, obs in (("training", training), ("holdout", holdout))},
              "metadata": training[0]["metadata"], "diagnostic_methods": {}, "initializations": []}
    starts, baseline = [], {}
    for method in ("PARK", "HORAUD"):
        x, y, matrix_residual = solve_method(training, method)
        z = pack(x, y); baseline[method] = (x, y); starts.append((method, z))
        report["diagnostic_methods"]["matrix_" + method] = {
            "notice": NOTICE, "T_base_camera": x.tolist(), "T_ee_marker": y.tolist(),
            "matrix_residual": matrix_residual, "training": evaluate(z, training, points),
            "holdout": evaluate(z, holdout, points)}
    rng = np.random.default_rng(seed)
    scale = np.tile([.07, .07, .07, .02, .02, .02], 2)
    starts.extend((f"PARK_jitter_{i}", starts[0][1] + rng.normal(size=12) * scale) for i in range(jitter_starts))
    # Exhaust all eight combinations for three two-solution observations. For
    # larger sessions this lexicographically capped search is explicitly partial.
    combos = itertools.islice(itertools.product(*(range(min(2, len(o["candidates"]))) for o in training)), branch_starts)
    for combo in combos:
        label = "IPPE_" + "".join(str(i) for i in combo)
        try:
            subset = [dict(o, C=o["candidates"][j]) for o, j in zip(training, combo)]
            x, y, _ = solve_method(subset, "PARK"); starts.append((label, pack(x, y)))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            report["initializations"].append({"name": label, "accepted": False, "error": str(exc)})
    fits = []
    for label, z in starts:
        try:
            sol = least_squares(residual, z, args=(training, points), max_nfev=max_nfev,
                                x_scale="jac", ftol=1e-11, xtol=1e-11, gtol=1e-11)
            ev = evaluate(sol.x, training, points)
            accepted = bool(sol.success and np.isfinite(sol.x).all() and ev["all_corners_positive_depth"])
            row = {"name": label, "accepted": accepted, "optimizer_success": bool(sol.success),
                   "nfev": sol.nfev, "cost": float(sol.cost), "rms_px": ev["mean_ray_corner_rms_px"],
                   "positive_depth": ev["all_corners_positive_depth"], "message": sol.message}
            report["initializations"].append(row)
            if accepted:
                fits.append((sol, label, row))
        except (ValueError, np.linalg.LinAlgError) as exc:
            report["initializations"].append({"name": label, "accepted": False, "error": str(exc)})
    if not fits:
        raise ValueError("No converged positive-depth diagnostic fit")
    # Crucially: this choice depends on training cost only, not holdout results.
    sol, label, _ = min(fits, key=lambda item: item[0].cost)
    x, y = unpack(sol.x)
    local_jac = local_jacobian(sol.x, training, points)
    scaled_jac = local_jac * np.tile([1., 1., 1., .1, .1, .1], 2)[None, :]
    singular = np.linalg.svd(scaled_jac, compute_uv=False)
    for fit, _, row in fits:
        xx, yy = unpack(fit.x)
        row.update(X_change_to_best=transform_change(x, xx), Y_change_to_best=transform_change(y, yy))
    report["diagnostic_methods"]["joint_reprojection"] = {
        "notice": NOTICE, "chosen_initialization": label, "T_base_camera": x.tolist(), "T_ee_marker": y.tolist(),
        "training": evaluate(sol.x, training, points), "holdout": evaluate(sol.x, holdout, points),
        "X_change_from_matrix_PARK": transform_change(baseline["PARK"][0], x),
        "Y_change_from_matrix_PARK": transform_change(baseline["PARK"][1], y),
        "jacobian": {"shape": list(local_jac.shape), "column_scales": "1 rad rotation; 0.1 m translation",
                     "coordinates": "Local R_new=Exp(dr)R with fixed origin; destination-frame dt. Central differences 1e-6 rad / 1e-7 m. Not an accuracy bound.",
                     "scaled_singular_values": singular.tolist(),
                     "scaled_condition_number": float(singular[0] / singular[-1]) if singular[-1] > 0 else None}}
    report["diagnostic_completed"] = True
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path, help="Explicit training sample.json files; no directory discovery")
    parser.add_argument("--holdout", action="append", type=Path, default=[], help="Explicit unused sample; repeat for multiple holdouts")
    parser.add_argument("--output", type=Path, help="New diagnostic report path; existing files are never overwritten")
    parser.add_argument("--robot-frame", default="base")
    parser.add_argument("--marker-size-m", type=float, default=.040)
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--jitter-starts", type=int, default=4)
    parser.add_argument("--branch-starts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7291)
    args = parser.parse_args(argv)
    try:
        if not np.isfinite(args.marker_size_m) or args.marker_size_m <= 0:
            raise ValueError("Marker size must be finite and positive")
        if args.output and args.output.exists():
            raise ValueError("Output already exists; choose a new path")
        training = [load_observation(p, args.marker_size_m, args.robot_frame) for p in args.samples]
        holdout = [load_observation(p, args.marker_size_m, args.robot_frame) for p in args.holdout]
        report = run_diagnostic(training, holdout, max_nfev=args.max_nfev, jitter_starts=args.jitter_starts,
                                branch_starts=args.branch_starts, seed=args.seed)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload)
        print(payload, end="")
        return 0
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
        print(json.dumps({"valid": False, "calibrated": False, "diagnostic_completed": False,
                          "notice": NOTICE, "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
