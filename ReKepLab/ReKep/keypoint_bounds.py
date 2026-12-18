"""Workspace filtering without simulation, Open3D or Numba dependencies."""
import numpy as np


def filter_points_by_bounds(points, bounds_min, bounds_max, strict=True):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be (N, 3)')
    lower = np.array(bounds_min, dtype=float, copy=True)
    upper = np.array(bounds_max, dtype=float, copy=True)
    if not strict:
        lower[:2] -= .1 * (upper[:2] - lower[:2])
        upper[:2] += .1 * (upper[:2] - lower[:2])
        lower[2] -= .1 * (upper[2] - lower[2])
    return np.isfinite(points).all(axis=1) & np.all((points >= lower) & (points <= upper), axis=1)
