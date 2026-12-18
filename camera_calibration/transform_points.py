#!/usr/bin/env python3
"""Offline camera-to-base point conversion with explicit frame/unit provenance.

This utility does not open a camera, connect to a robot, or send motion commands.
A provisional reference is usable for reproducible numerical experiments; its
validation status is returned with every conversion and is never promoted.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def transform_points(calibration, points, *, input_frame="color_optical", input_unit="m"):
    if input_frame != calibration["frames"]["camera"]:
        raise ValueError("Input points must already be in the calibration camera frame")
    if input_unit not in ("m", "mm"):
        raise ValueError("input_unit must be m or mm")
    t = np.asarray(calibration["T_base_camera"], dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-10)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-6):
        raise ValueError("T_base_camera must be a finite rigid 4x4 transform")
    if calibration.get("translation_unit") != "m":
        raise ValueError("Calibration translation unit must be metres")
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim == 1:
        xyz = xyz[None, :]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Points must be finite Nx3 XYZ coordinates")
    if input_unit == "mm":
        xyz = xyz / 1000.
    return xyz @ t[:3, :3].T + t[:3, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--point", type=float, nargs=3, action="append", required=True,
                    metavar=("X", "Y", "Z"), help="Repeat for multiple 3D points")
    ap.add_argument("--input-frame", default="color_optical")
    ap.add_argument("--input-unit", choices=("m", "mm"), default="m")
    args = ap.parse_args()
    payload = args.calibration.read_bytes()
    calibration = json.loads(payload)
    transformed = transform_points(calibration, args.point,
                                   input_frame=args.input_frame, input_unit=args.input_unit)
    print(json.dumps({"baseline_id": calibration["baseline_id"],
                      "calibration_sha256": hashlib.sha256(payload).hexdigest(),
                      "reference_status": calibration["status"],
                      "physical_accuracy_verified": calibration["physical_accuracy_verified"],
                      "independent_validation_passed": calibration["independent_validation_passed"],
                      "output_frame": calibration["frames"]["base"], "output_unit": "m",
                      "points_base": transformed.tolist()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
