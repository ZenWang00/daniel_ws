"""Check straight-pencil consistency using only the proposed measured keypoints.

This reports incompatible depths. It does not replace points, extrapolate a tip,
infer an object length, assign semantic roles, or grant motion permission.
"""
from itertools import combinations
import numpy as np


def audit_pencil(keypoints, object_id='pencil', tolerance_m=.005):
    selected = [k for k in keypoints if k['object_id'] == object_id]
    xyz = np.array([k['position_base_m'] for k in selected], dtype=float)
    if xyz.shape != (len(selected), 3) or not np.isfinite(xyz).all() or len(xyz) < 3:
        return dict(axis_supported=False, supported_ids=[], inconsistent_ids=[k['keypoint_id'] for k in selected],
                    reason='Need at least three finite pencil keypoints', motion_ready=False)
    best = None
    for ids in combinations(range(len(xyz)), 3):
        sample = xyz[list(ids)]
        center = sample.mean(axis=0)
        _, _, vectors = np.linalg.svd(sample-center, full_matrices=False)
        axis = vectors[0]
        if np.ptp((sample-center)@axis) < .04:
            continue
        residuals = np.linalg.norm(np.cross(xyz-center, axis), axis=1)
        supported = residuals <= tolerance_m
        if not supported.any():
            continue
        score = (int(supported.sum()), -float(np.median(residuals[supported])))
        if best is None or score > best[0]:
            best = score, supported, residuals, center, axis
    if best is None:
        return dict(axis_supported=False, supported_ids=[], inconsistent_ids=[k['keypoint_id'] for k in selected],
                    reason='Pencil keypoints do not span 4 cm', motion_ready=False)
    _, supported, residuals, center, axis = best
    depth_majority = supported.sum() >= max(3, len(xyz)//2+1)
    pixel_outliers = []
    if all('pixel_yx' in k for k in selected):
        pixels = np.asarray([k['pixel_yx'] for k in selected], dtype=float)
        pixel_best = None
        for i, j in combinations(range(len(pixels)), 2):
            direction = pixels[j]-pixels[i]
            length = np.linalg.norm(direction)
            if length < 30:
                continue
            direction /= length
            delta = pixels-pixels[i]
            errors = np.abs(delta[:, 0]*direction[1]-delta[:, 1]*direction[0])
            good = errors <= 3.
            score = (int(good.sum()), -float(np.median(errors[good])))
            if pixel_best is None or score > pixel_best[0]:
                pixel_best = score, good
        if pixel_best is None or pixel_best[1].sum() <= len(pixels)//2:
            supported[:] = False
        else:
            good = pixel_best[1]
            pixel_outliers = [k['keypoint_id'] for k, ok in zip(selected, good) if not ok]
            supported &= good
    span = np.ptp((xyz[supported]-center)@axis) if supported.any() else 0.
    return dict(axis_supported=bool(depth_majority and supported.sum() >= 3 and span >= .04), tolerance_m=tolerance_m,
                pixel_inconsistent_ids=pixel_outliers,
                supported_ids=[k['keypoint_id'] for k, good in zip(selected, supported) if good],
                inconsistent_ids=[k['keypoint_id'] for k, good in zip(selected, supported) if not good],
                residual_m_by_id={str(k['keypoint_id']): float(r) for k, r in zip(selected, residuals)},
                observed_span_m=float(span), motion_ready=False,
                note='Observed keypoint span is not the physical pencil length; semantic axis direction remains unassigned')
