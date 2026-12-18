"""Original per-cup GraspNet matching, with robot-specific validation injected.

Adapted from main@7f1d398 cup_pair_grasps.py: same optical seed visibility,
15 cm context, nearest-keypoint ordering and mutually separated pregrasps.
"""
from itertools import combinations

import numpy as np


CUP_CONTEXT_M = .15
WORKSPACE_CONTEXT_M = .10
PREGRASP_DISTANCE_M = .07


class InvalidGraspError(ValueError):
    """Robot validator rejected this candidate, so selection may try the next."""


class NoFeasibleGraspError(ValueError):
    """A complete mutually compatible set of cup grasps was not found."""


def _inputs(arrays, masks):
    depth = np.asarray(arrays["depth"])
    k = np.asarray(arrays["intrinsic"], dtype=float)
    transform = np.asarray(arrays["T_base_camera"], dtype=float)
    masks = np.asarray(masks)
    if (depth.ndim != 2 or depth.dtype.kind != "f" or masks.ndim != 3
            or masks.shape[0] < 1 or masks.shape[1:] != depth.shape or masks.dtype != bool):
        raise ValueError("Expected same-frame optical depth and one boolean mask per cup")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("Invalid color intrinsics")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Invalid optical-to-base transform")
    # A seed belonging to two masks cannot identify a cup.
    return depth, k, transform, masks & (masks.sum(axis=0) == 1)


def on_visible_cup(optical_xyz, intrinsic, depth, mask):
    xyz = np.asarray(optical_xyz)
    accepted = np.zeros(len(xyz), dtype=bool)
    positive = np.flatnonzero(np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0))
    projected = xyz[positive] @ intrinsic.T
    uv = np.rint(projected[:, :2] / projected[:, 2:3])
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1])
              & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0]))
    rows = positive[inside]
    u, v = uv[inside].astype(int).T
    accepted[rows] = mask[v, u] & (np.abs(depth[v, u] - xyz[rows, 2]) <= .002)
    return accepted


def build_cloud(arrays, masks, bounds_min, bounds_max):
    depth, k, transform, masks = _inputs(arrays, masks)
    bounds_min, bounds_max = np.asarray(bounds_min), np.asarray(bounds_max)
    if (bounds_min.shape != (3,) or bounds_max.shape != (3,)
            or not np.isfinite([bounds_min, bounds_max]).all() or np.any(bounds_min >= bounds_max)):
        raise ValueError("Invalid robot workspace bounds")
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    cloud = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
    base = cloud @ transform[:3, :3].T + transform[:3, 3]
    inside = ((base >= bounds_min - WORKSPACE_CONTEXT_M)
              & (base <= bounds_max + WORKSPACE_CONTEXT_M)).all(axis=1)
    cloud, base = cloud[inside], base[inside]
    keep = np.zeros(len(cloud), dtype=bool)
    boxes = []
    for slot, mask in enumerate(masks):
        surface = base[on_visible_cup(cloud, k, depth, mask)]
        if not len(surface):
            raise NoFeasibleGraspError(f"Cup {slot + 1} has no unambiguous measured depth in workspace")
        lo, hi = surface.min(axis=0) - CUP_CONTEXT_M, surface.max(axis=0) + CUP_CONTEXT_M
        keep |= ((base >= lo) & (base <= hi)).all(axis=1)
        boxes.append([lo.tolist(), hi.tolist()])
    cloud = cloud[keep].astype(np.float32)
    return cloud, dict(cup_context_m=CUP_CONTEXT_M, workspace_context_m=WORKSPACE_CONTEXT_M,
                       context_bounds_per_cup=boxes, context_point_count=len(cloud))


def select_grasps(rows, arrays, masks, ids, points, validator, object_names=None,
                  min_pregrasp_xy_m=.02):
    """Select one feasible grasp per cup, retaining original IDs and source geometry.

    validator(center_base, rotation_base, width_m, depth_m) returns a mapping with
    pregrasp_pose_world and close_pose_world (xyz + xyzw, each length 7). It raises
    InvalidGraspError only for candidate infeasibility; programming errors propagate.
    """
    depth, k, transform, masks = _inputs(arrays, masks)
    rows = np.asarray(rows, dtype=float)
    points = np.asarray(points, dtype=float)
    ids = list(ids)
    count = len(masks)
    names = list(object_names) if object_names is not None else [f"cup_{i+1:02d}" for i in range(count)]
    if (rows.ndim != 2 or rows.shape[1] != 17 or points.shape != (count, 3)
            or not np.isfinite(points).all() or len(ids) != count or len(set(ids)) != count
            or any(type(i) is not int or i < 0 for i in ids)
            or len(names) != count or len(set(names)) != count):
        raise ValueError("Expected N distinct cup IDs, N measured points and Mx17 GraspNet rows")
    if not np.isfinite(min_pregrasp_xy_m) or min_pregrasp_xy_m <= 0:
        raise ValueError("Minimum pregrasp separation must be positive")
    if not len(rows):
        raise NoFeasibleGraspError("GraspNet returned no candidates")
    centers = rows[:, 13:16] @ transform[:3, :3].T + transform[:3, 3]
    ordered = []
    for mask, point, name in zip(masks, points, names):
        indices = np.flatnonzero(on_visible_cup(rows[:, 13:16], k, depth, mask))
        if not len(indices):
            raise NoFeasibleGraspError(f"No candidate seed lies on measured visible surface of {name}")
        distances = np.linalg.norm(centers[indices] - point, axis=1)
        ordered.append(indices[np.argsort(distances, kind="stable")])
    validated, rejected = {}, {}

    def options(slot):
        for row_index in ordered[slot]:
            index = int(row_index)
            if index in rejected:
                continue
            if index not in validated:
                row = rows[index]
                rotation = transform[:3, :3] @ row[4:13].reshape(3, 3)
                try:
                    if (not np.isfinite(row).all() or row[3] <= 0 or np.linalg.det(rotation) <= 0
                            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)):
                        raise InvalidGraspError("Invalid GraspNet geometry")
                    result = dict(validator(centers[index].copy(), rotation.copy(), float(row[1]), float(row[3])))
                    for label in ("pregrasp_pose_world", "close_pose_world"):
                        pose = np.asarray(result[label], dtype=float)
                        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-4):
                            raise ValueError("Robot validator returned an invalid pose: " + label)
                        result[label] = pose.tolist()
                    result.update(selected_index=index, center_world=centers[index].tolist(),
                                  rotation_world=rotation.tolist(), approach_world=rotation[:, 0].tolist(),
                                  width_m=float(row[1]), depth_m=float(row[3]), score=float(row[0]))
                    validated[index] = result
                except InvalidGraspError as exc:
                    rejected[index] = str(exc)
                    continue
            yield validated[index]

    def separated(a, b):
        return np.linalg.norm(np.subtract(a["pregrasp_pose_world"][:2], b["pregrasp_pose_world"][:2])) > min_pregrasp_xy_m

    selected = [next(options(slot), None) for slot in range(count)]
    if any(grasp is None for grasp in selected):
        missing = [name for name, grasp in zip(names, selected) if grasp is None]
        raise NoFeasibleGraspError("No feasible grasp for " + ", ".join(missing) + f"; rejected rows: {rejected}")
    if any(not separated(a, b) for a, b in combinations(selected, 2)):
        def search(partial):
            if len(partial) == count:
                return partial
            for grasp in options(len(partial)):
                if all(separated(grasp, other) for other in partial):
                    result = search([*partial, grasp])
                    if result is not None:
                        return result
            return None
        selected = search([])
        if selected is None:
            raise NoFeasibleGraspError("No mutually separated pregrasp XY regions for all cups")
    return [dict(grasp, object_name=name, keypoint_index=key, keypoint_world=point.tolist(),
                 distance_m=float(np.linalg.norm(np.asarray(grasp["center_world"]) - point)))
            for grasp, name, key, point in zip(selected, names, ids, points)]
