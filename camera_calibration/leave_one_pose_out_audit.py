#!/usr/bin/env python3
"""Five complete-pose folds; offline audit, never a calibration release.

Example: python -B leave_one_pose_out_audit.py sample1.json ... sample5.json
  --reference existing_all5_diagnostic.json --output-dir NEW_DIRECTORY

The held-out pose does not enter fitting, initialization, or start selection.
No frame selection, exclusions, hardware access, or production-solver changes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from joint_reprojection_diagnostic import (
    NOTICE, check_inputs, load_observation, local_jacobian, object_points,
    pack, predict, run_diagnostic, transform_change,
)


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def pairwise_spread(transforms):
    differences = [transform_change(a, b) for i, a in enumerate(transforms) for b in transforms[i + 1:]]
    return {"translation_m_max": max(d["translation_m"] for d in differences),
            "rotation_deg_max": max(d["rotation_deg"] for d in differences)}


def audit(samples, reference_path, output_dir, max_nfev=300, branch_starts=16):
    if len(samples) != 5:
        raise ValueError("This audit requires exactly five explicit complete-pose samples")
    observations = [load_observation(p) for p in samples]
    check_inputs(observations, [])
    source_bytes = reference_path.read_bytes()
    reference = json.loads(source_bytes)
    actual = {(o["path"], o["sha256"]) for o in observations}
    expected = {(r["path"], r["sha256"]) for r in reference["inputs"]["training"]}
    if actual != expected or reference["inputs"]["holdout"]:
        raise ValueError("Reference must have trained on exactly these five unchanged files with no holdout")
    reference_joint = reference["diagnostic_methods"]["joint_reprojection"]
    x_ref = np.array(reference_joint["T_base_camera"])
    y_ref = np.array(reference_joint["T_ee_marker"])
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {"valid": False, "calibrated": False, "notice": NOTICE,
              "scope": "Pose-level cross-validation and image/matrix consistency; no independent physical accuracy ground truth.",
              "reference_report": str(reference_path.resolve()),
              "reference_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
              "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "fold_policy": "Each of five complete poses is held out once; all frames of that pose remain held out.",
              "fold_settings": {"max_nfev": max_nfev, "jitter_starts": 4, "branch_starts": branch_starts, "seed": 7291},
              "inputs": [{k: o[k] for k in ("id", "path", "sha256")} for o in observations],
              "folds": []}
    xs, ys = [], []
    for i, held in enumerate(observations):
        training = [o for j, o in enumerate(observations) if j != i]
        fold = run_diagnostic(training, [held], max_nfev=max_nfev, branch_starts=branch_starts)
        filename = f"fold_{i + 1}_holdout_{Path(held['path']).parent.name}.json"
        save(output_dir / filename, fold)
        best = fold["diagnostic_methods"]["joint_reprojection"]
        x, y = np.array(best["T_base_camera"]), np.array(best["T_ee_marker"])
        xs.append(x); ys.append(y)
        predictions = best["holdout"]["samples"][0]
        row = {"heldout_pose": Path(held["path"]).parent.name, "heldout_sample_id": held["id"],
               "report": str((output_dir / filename).resolve()),
               "training_rms_px": best["training"]["mean_ray_corner_rms_px"],
               "holdout_rms_px": best["holdout"]["mean_ray_corner_rms_px"],
               "holdout_all_frames_rms_px": best["holdout"]["all_frames_corner_rms_px"],
               "holdout_positive_depth": best["holdout"]["all_corners_positive_depth"],
               "holdout_C_vs_PnP_translation_m": predictions["C_vs_independent_PnP_translation_m"],
               "holdout_C_vs_PnP_rotation_deg": predictions["C_vs_independent_PnP_rotation_deg"],
               "X_change_from_all5": transform_change(x_ref, x),
               "Y_change_from_all5": transform_change(y_ref, y),
               "local_scaled_condition_number": best["jacobian"]["scaled_condition_number"],
               "matrix_PARK_holdout_rms_px": fold["diagnostic_methods"]["matrix_PARK"]["holdout"]["mean_ray_corner_rms_px"],
               "matrix_HORAUD_holdout_rms_px": fold["diagnostic_methods"]["matrix_HORAUD"]["holdout"]["mean_ray_corner_rms_px"],
               "initialization_results": [{k: r.get(k) for k in ("name", "accepted", "rms_px", "error")}
                                          for r in fold["initializations"]]}
        report["folds"].append(row)
        print(json.dumps({k: row[k] for k in ("heldout_pose", "training_rms_px", "holdout_rms_px",
                                             "X_change_from_all5", "Y_change_from_all5")}), flush=True)
    report["fold_X_pairwise_spread"] = pairwise_spread(xs)
    report["fold_Y_pairwise_spread"] = pairwise_spread(ys)
    holdout_rms = np.array([f["holdout_rms_px"] for f in report["folds"]])
    report["heldout_summary"] = {"equal_pose_corner_rms_px": float(np.sqrt(np.mean(holdout_rms ** 2))),
                                 "median_pose_rms_px": float(np.median(holdout_rms)),
                                 "max_pose_rms_px": float(holdout_rms.max()),
                                 "note": "Folds share training poses; these are not independent confidence intervals."}
    points = object_points(.04)
    z_ref = pack(x_ref, y_ref)
    corner_audit = {"valid": False, "calibrated": False, "notice": NOTICE,
                    "residual_sign": "predicted minus observed mean ray, scaled by fx/fy; +x right, +y down in ideal undistorted pixels",
                    "corner_order": "ArUco encoded order: (-h,+h),(+h,+h),(+h,-h),(-h,-h) in marker XY",
                    "poses": []}
    for o in observations:
        prediction, depth, _ = predict(z_ref, o, points)
        e = (prediction - o["mean_rays"]) * o["focal"]
        jitter = (o["rays"] - o["mean_rays"]) * o["focal"]
        p = points @ o["C"][:3, :3].T + o["C"][:3, 3]
        independent = (p[:, :2] / p[:, 2, None] - o["mean_rays"]) * o["focal"]
        corners = [{"corner": k, "dx_px": float(e[k, 0]), "dy_px": float(e[k, 1]),
                    "norm_px": float(np.linalg.norm(e[k])),
                    "raw_frame_x_std_px": float(jitter[:, k, 0].std(ddof=1)),
                    "raw_frame_y_std_px": float(jitter[:, k, 1].std(ddof=1))} for k in range(4)]
        corner_audit["poses"].append({"pose": Path(o["path"]).parent.name, "corners": corners,
                                      "joint_corner_rms_px": float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))),
                                      "mean_dx_px": float(e[:, 0].mean()), "mean_dy_px": float(e[:, 1].mean()),
                                      "independent_PnP_corner_rms_px": float(np.sqrt(np.mean(np.sum(independent ** 2, axis=1)))),
                                      "raw_corner_jitter_rms_px": float(np.sqrt(np.mean(np.sum(jitter ** 2, axis=2)))),
                                      "min_corner_depth_m": float(depth.min())})
    jac = local_jacobian(z_ref, observations, points)
    scales = np.tile([1., 1., 1., .1, .1, .1], 2)
    _, singular, vh = np.linalg.svd(jac * scales[None, :], full_matrices=False)
    corner_audit["observability"] = {"jacobian_shape": list(jac.shape),
        "coordinates": "Local R_new=Exp(dr)R, fixed origin; destination-frame translation. Column scales 1 rad / 0.1 m.",
        "scaled_singular_values": singular.tolist(), "scaled_condition_number": float(singular[0] / singular[-1]),
        "weakest_modes": [{"singular_value": float(singular[-i]),
                            "X_dr_rad": (vh[-i] * scales)[:3].tolist(),
                            "X_dt_m": (vh[-i] * scales)[3:6].tolist(),
                            "Y_dr_rad": (vh[-i] * scales)[6:9].tolist(),
                            "Y_dt_m": (vh[-i] * scales)[9:].tolist()} for i in (1, 2)],
        "limitation": "Local sensitivity only, with arbitrary specified parameter scales; no physical accuracy or uncertainty bound."}
    corner_audit["matrix_baselines"] = {m: {"matrix_residual": reference["diagnostic_methods"][m]["matrix_residual"],
                                           "training_rms_px": reference["diagnostic_methods"][m]["training"]["mean_ray_corner_rms_px"]}
                                        for m in ("matrix_PARK", "matrix_HORAUD")}
    save(output_dir / "all5_corner_residuals_and_observability.json", corner_audit)
    report["all5_corner_audit"] = str((output_dir / "all5_corner_residuals_and_observability.json").resolve())
    report["all5_joint_training_rms_px"] = reference_joint["training"]["mean_ray_corner_rms_px"]
    save(output_dir / "loo_summary.json", report)
    print(json.dumps({"summary": str((output_dir / 'loo_summary.json').resolve()),
                      "heldout_summary": report["heldout_summary"],
                      "fold_X_pairwise_spread": report["fold_X_pairwise_spread"],
                      "fold_Y_pairwise_spread": report["fold_Y_pairwise_spread"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--branch-starts", type=int, default=16)
    args = parser.parse_args()
    audit(args.samples, args.reference, args.output_dir, args.max_nfev, args.branch_starts)


if __name__ == "__main__":
    main()
