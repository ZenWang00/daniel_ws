#!/usr/bin/env python3
"""Reproduce a frozen numerical reference offline, without editing the reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from joint_reprojection_diagnostic import load_observation, run_diagnostic
from leave_one_pose_out_audit import audit
from solve_eye_to_hand import difference


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--with-loo", action="store_true")
    args = ap.parse_args()
    root = args.baseline.resolve().parent
    frozen = json.loads(args.baseline.read_text())
    if frozen["method"]["name"] != "fixed_40mm_joint_reprojection_all5":
        raise ValueError("This reproducer implements the primary fixed-40-mm reference only")
    paths = []
    for source in frozen["dataset"]["samples"]:
        path = root / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Frozen sample hash mismatch: {path}")
        paths.append(path)
    observations = [load_observation(p) for p in paths]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run_diagnostic(observations, [], max_nfev=300, jitter_starts=4, branch_starts=16)
    refit = args.output_dir / "refit_all5.json"
    refit.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    joint = result["diagnostic_methods"]["joint_reprojection"]
    dt, dr = difference(np.array(frozen["T_base_camera"]), np.array(joint["T_base_camera"]))
    comparison = {"baseline_id": frozen["baseline_id"], "reference_unchanged": True,
                  "valid": False, "calibrated": False,
                  "camera_translation_difference_m": dt, "camera_rotation_difference_deg": dr,
                  "training_rms_px": joint["training"]["mean_ray_corner_rms_px"],
                  "notice": "Numerical reproduction is not physical accuracy verification."}
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    if args.with_loo:
        audit(paths, refit, args.output_dir / "loo", max_nfev=300, branch_starts=16)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
