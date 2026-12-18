#!/usr/bin/env python3
"""Offline hypothesis comparison; never promotes a hypothesis to calibration.

Each whole-pose holdout is excluded from initialization, fitting and selection.
Changing target geometry or ignoring distortion is a diagnostic counterfactual,
not an update to the measured target or the factory camera intrinsics.
"""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from joint_reprojection_diagnostic import (
    check_inputs, load_observation, object_points, pack, unpack,
)
from solve_eye_to_hand import difference, inverse, solve_method

MODELS = {
    "measured_square_sdk": [],
    "aspect_hypothesis": [("log_aspect", np.log(.95), np.log(1.05))],
    "size_hypothesis": [("log_scale", np.log(.9), np.log(1.1))],
    "size_aspect_hypothesis": [("log_scale", np.log(.9), np.log(1.1)),
                              ("log_aspect", np.log(.95), np.log(1.05))],
    "saddle_hypothesis": [("saddle_m", -.001, .001)],
    "ignore_distortion_counterfactual": [],
}


def target(model, extra):
    values = dict(zip((x[0] for x in MODELS[model]), extra))
    scale = np.exp(values.get("log_scale", 0.))
    aspect = np.exp(values.get("log_aspect", 0.))
    pts = object_points(.040) * scale
    pts[:, 0] *= np.sqrt(aspect)
    pts[:, 1] /= np.sqrt(aspect)
    pts[:, 2] = np.array([1., -1., 1., -1.]) * values.get("saddle_m", 0.)
    return pts


def prepare(observations, model):
    obs = copy.deepcopy(observations)
    if model == "ignore_distortion_counterfactual":
        for o in obs:
            raw = json.loads(Path(o["path"]).read_text())
            intr = raw["color_intrinsics"]
            px = np.array([f["corners_px"] for f in raw["frames"]])
            o["rays"] = (px - [intr["ppx"], intr["ppy"]]) / o["focal"]
            o["mean_rays"] = o["rays"].mean(axis=0)
    # Reinitialize PnP from training inputs under the specified image model.
    for o in obs:
        pts = object_points(.040)
        ans = cv2.solvePnPGeneric(pts, np.ascontiguousarray(o["mean_rays"]),
                                 np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        choices = []
        for rv, tv in zip(ans[1], ans[2]):
            rotation, _ = cv2.Rodrigues(rv)
            camera = pts @ rotation.T + tv.ravel()
            if np.all(camera[:, 2] > 0):
                cost = np.sum(((camera[:, :2] / camera[:, 2, None] - o["mean_rays"]) * o["focal"]) ** 2)
                c = np.eye(4); c[:3, :3] = rotation; c[:3, 3] = tv.ravel()
                choices.append((float(cost), c))
        if not choices:
            raise ValueError("No positive-depth PnP initialization")
        o["C"] = min(choices, key=lambda q: q[0])[1]
    return obs


def predictions(z, obs, model):
    x, y = unpack(z[:12]); pts = target(model, z[12:])
    result = []
    for o in obs:
        c = inverse(x) @ o["G"] @ y
        p = pts @ c[:3, :3].T + c[:3, 3]
        q = p[:, :2] / np.maximum(p[:, 2, None], 1e-6)
        result.append((q, p[:, 2]))
    return result


def residual(z, obs, model):
    return np.concatenate([((q - o["mean_rays"]) * o["focal"]).ravel()
                           for o, (q, _) in zip(obs, predictions(z, obs, model))])


def metrics(z, obs, model):
    rows, all_sq = [], []
    for o, (q, depth) in zip(obs, predictions(z, obs, model)):
        sq = np.sum(((q - o["mean_rays"]) * o["focal"]) ** 2, axis=1)
        rows.append({"id": o["id"], "pose": Path(o["path"]).parent.name,
                     "rms_px": float(np.sqrt(sq.mean())), "positive_depth": bool(np.all(depth > 0))})
        all_sq.extend(sq)
    return {"rms_px": float(np.sqrt(np.mean(all_sq))) if all_sq else None, "poses": rows}


def fit(train, holdout, model):
    train, holdout = prepare(train, model), prepare(holdout, model)
    check_inputs(train, holdout)
    extra = MODELS[model]
    lo = np.r_[np.full(12, -np.inf), [v[1] for v in extra]]
    hi = np.r_[np.full(12, np.inf), [v[2] for v in extra]]
    starts = []
    for method in ("PARK", "HORAUD"):
        x, y, _ = solve_method(train, method)
        starts.append((method, np.r_[pack(x, y), np.zeros(len(extra))]))
    rng = np.random.default_rng(319)
    jitter = starts[0][1].copy()
    jitter[:12] += rng.normal(size=12) * np.tile([.05] * 3 + [.015] * 3, 2)
    starts.append(("PARK_local_perturbation", jitter))
    candidates, notes = [], []
    for name, z in starts:
        sol = least_squares(residual, z, args=(train, model), bounds=(lo, hi),
                            x_scale="jac", max_nfev=300, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        positive = all(np.all(d > 0) for _, d in predictions(sol.x, train, model))
        notes.append({"initialization": name, "success": bool(sol.success),
                      "positive_depth": bool(positive), "cost": float(sol.cost), "nfev": sol.nfev})
        if sol.success and positive and np.isfinite(sol.x).all():
            candidates.append(sol)
    if not candidates:
        return {"error": "no converged positive-depth solution", "starts": notes}
    best = min(candidates, key=lambda x: x.cost)  # Training cost only.
    x, y = unpack(best.x[:12])
    pts = target(model, best.x[12:])
    params = {v[0]: float(q) for v, q in zip(extra, best.x[12:])}
    return {"training": metrics(best.x, train, model), "holdout": metrics(best.x, holdout, model),
            "parameters": params,
            "target_width_mm": float(np.ptp(pts[:, 0]) * 1000),
            "target_height_mm": float(np.ptp(pts[:, 1]) * 1000),
            "parameter_at_bound": any(min(abs(q-v[1]), abs(q-v[2])) < 1e-5 for v, q in zip(extra, best.x[12:])),
            "T_base_camera_diagnostic": x.tolist(), "T_ee_marker_diagnostic": y.tolist(),
            "starts": notes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError("Do not overwrite an existing audit")
    names = ["pose_01_repeat", "pose_02", "pose_03", "pose_04", "pose_05"]
    obs = [load_observation(args.session / n / "sample.json") for n in names]
    report = {"valid": False, "calibrated": False, "scope": "Counterfactual model sensitivity only; no model automatically accepted.",
              "cautions": ["Five folds are correlated, not independent experiments.",
                           "Exploratory models were compared using these same five poses; cross-validation is not fresh external validation.",
                           "A better fitted target size/shape does not prove physical deformation or identify which camera/model error caused it.",
                           "Ignoring metadata distortion is a counterfactual, not an approved correction."],
              "models": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        row = {"all5": fit(obs, [], model), "leave_one_pose_out": []}
        for k in range(5):
            r = fit(obs[:k] + obs[k+1:], [obs[k]], model)
            r["held_out_pose"] = names[k]; row["leave_one_pose_out"].append(r)
        report["models"][model] = row
        print(json.dumps({"model": model, "all5_rms": row["all5"].get("training", {}).get("rms_px"),
                          "LOO_rms": [r.get("holdout", {}).get("rms_px") for r in row["leave_one_pose_out"]],
                          "parameters": row["all5"].get("parameters")}), flush=True)
    baseline = report["models"]["measured_square_sdk"]["all5"]["T_base_camera_diagnostic"]
    for row in report["models"].values():
        if "T_base_camera_diagnostic" in row["all5"]:
            dt, dr = difference(np.array(baseline), np.array(row["all5"]["T_base_camera_diagnostic"]))
            row["X_difference_from_measured_square"] = {"translation_mm": dt*1000, "rotation_deg": dr}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False); f.write("\n")


if __name__ == "__main__":
    main()
