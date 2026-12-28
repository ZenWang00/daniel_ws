"""Original per-cup GraspNet matching, with robot-specific validation injected.

Adapted from main@7f1d398 cup_pair_grasps.py: same optical seed visibility,
15 cm context, nearest-keypoint ordering and mutually separated pregrasps.
"""
from itertools import combinations

import numpy as np


CUP_CONTEXT_M = .15
# GraspNet runs once per range on the same frame: only the points this close to a
# target surface, and None for the whole context cloud. How much table it needs to
# recognise a thin object varies between scenes, so no single range is reliable.
GENERATION_RANGES_M = (.03, .12, .15, None)
WORKSPACE_CONTEXT_M = .10
PREGRASP_DISTANCE_M = .07
# About the approach axis: the same two-finger grasp with the jaws exchanged.
HALF_TURN = np.diag([1., -1., -1.])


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


def audit_visible_cups(optical_xyz, arrays, masks, ids, object_names=None, include_rows=True):
    """Explain the existing optical surface test for every cup, without filtering.

    Reasons identify the first failed condition. A candidate outside one cup may
    belong to another. Summary mode avoids constructing per-point JSON records
    for the full input cloud; it uses exactly the same acceptance arithmetic.
    """
    depth, k, _, unique_masks = _inputs(arrays, masks)
    masks = np.asarray(masks)
    xyz = np.asarray(optical_xyz)
    ids = list(ids)
    names = list(object_names) if object_names is not None else [f"cup_{i+1:02d}" for i in range(len(masks))]
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(ids) != len(masks)
            or len(names) != len(masks) or any(type(i) is not int for i in ids)):
        raise ValueError("Surface audit needs Nx3 optical points and one ID/name per cup")
    finite = np.isfinite(xyz).all(axis=1)
    positive = finite & (xyz[:, 2] > 0)
    positive_rows = np.flatnonzero(positive)
    uv = np.full((len(xyz), 2), np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        projected = xyz[positive_rows] @ k.T
        uv[positive_rows] = np.rint(projected[:, :2] / projected[:, 2:3])
    inside = (positive & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1])
              & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0]))
    inside_rows = np.flatnonzero(inside)
    u, v = uv[inside_rows].astype(int).T
    observed = np.full(len(xyz), np.nan)
    errors = np.full(len(xyz), np.nan)
    depth_matches = np.zeros(len(xyz), dtype=bool)
    observed[inside_rows] = depth[v, u]
    # Preserve the original subtraction dtype, including float32 boundary cases.
    measured_errors = np.abs(depth[v, u] - xyz[inside_rows, 2])
    errors[inside_rows] = measured_errors
    depth_matches[inside_rows] = measured_errors <= .002
    hits = np.zeros((len(masks), len(xyz)), dtype=bool)
    hits[:, inside_rows] = masks[:, v, u]
    hit_count = hits.sum(axis=0)
    reason_names = ("nonfinite", "nonpositive_z", "out_of_image", "outside_mask",
                    "ambiguous_mask", "invalid_depth", "depth_mismatch")
    report = dict(schema_version=1, row_count=len(xyz), coordinate_frame="color_optical",
                  depth_tolerance_m=.002, reason_policy="first_failed_condition_per_cup", cups=[])

    def number(value):
        return float(value) if np.isfinite(value) else None

    for slot, (mask, key, name) in enumerate(zip(unique_masks, ids, names)):
        accepted = np.zeros(len(xyz), dtype=bool)
        accepted[inside_rows] = mask[v, u] & depth_matches[inside_rows]
        reasons = np.full(len(xyz), "accepted", dtype="<U32")
        # Set later failures first so earlier conditions have precedence.
        reasons[~accepted] = "depth_mismatch"
        reasons[~accepted & (~np.isfinite(observed) | (observed <= 0))] = "invalid_depth"
        reasons[inside & hits[slot] & (hit_count > 1)] = "ambiguous_mask"
        reasons[inside & ~hits[slot]] = "outside_mask"
        reasons[positive & ~inside] = "out_of_image"
        reasons[finite & ~positive] = "nonpositive_z"
        reasons[~finite] = "nonfinite"
        cup = dict(object_name=name, keypoint_id=key, mask_slot=slot,
                   accepted_count=int(accepted.sum()),
                   rejection_counts={reason: int((reasons == reason).sum()) for reason in reason_names})
        if include_rows:
            cup["accepted_row_indices"] = np.flatnonzero(accepted).tolist()
            cup["rows"] = []
            for index in range(len(xyz)):
                members = np.flatnonzero(hits[:, index]).tolist()
                pixel = [int(uv[index, 1]), int(uv[index, 0])] if np.isfinite(uv[index]).all() else None
                cup["rows"].append(dict(row_index=index,
                    optical_xyz_m=[number(value) for value in xyz[index]], pixel_rc=pixel,
                    finite_xyz=bool(finite[index]), positive_z=bool(positive[index]), inside_image=bool(inside[index]),
                    raw_mask_slots=members, unique_mask_slot=members[0] if len(members) == 1 else None,
                    observed_depth_m=number(observed[index]), depth_error_m=number(errors[index]),
                    accepted=bool(accepted[index]), rejection_reason=None if accepted[index] else str(reasons[index])))
        report["cups"].append(cup)
    return report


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


def generation_masks(cloud, arrays, masks):
    """Return one boolean row per generation range, marking the points it uses."""
    from scipy.spatial import cKDTree
    depth, k, _, masks = _inputs(arrays, masks)
    surface = np.zeros(len(cloud), dtype=bool)
    for mask in masks:
        surface |= on_visible_cup(cloud, k, depth, mask)
    if not surface.any():
        raise NoFeasibleGraspError("No unambiguous measured target surface in the point cloud")
    distances, _ = cKDTree(cloud[surface]).query(cloud)
    return np.stack([np.ones(len(cloud), dtype=bool) if limit is None else distances <= limit
                     for limit in GENERATION_RANGES_M])


def select_grasps(rows, arrays, masks, ids, points, validator, object_names=None,
                  min_pregrasp_xy_m=.02, diagnostics=None, require_all=True):
    """Select one feasible grasp per cup, retaining original IDs and source geometry.

    With ``require_all`` false, cups without a feasible grasp are left out as long
    as one cup has a grasp.

    validator(center_base, rotation_base, width_m, depth_m) returns a mapping with
    pregrasp_pose_world and close_pose_world (xyz + xyzw, each length 7), and may
    set half_turn when those poses exchange the two jaws. It raises
    InvalidGraspError only for candidate infeasibility; programming errors propagate.
    """
    if diagnostics is not None:
        diagnostics.update(schema_version=1, status="running", candidate_order=[],
                           validation={}, validator_call_order=[], separation_checks=[],
                           backtracking_started=False, selected_indices=[])
    try:
        result = _select_grasps(rows, arrays, masks, ids, points, validator, object_names,
                                min_pregrasp_xy_m, diagnostics, require_all)
    except Exception as error:
        if diagnostics is not None:
            diagnostics.update(status="error", error=dict(type=type(error).__name__, message=str(error)))
        raise
    if diagnostics is not None:
        diagnostics.update(status="selected", selected_indices=[grasp["selected_index"] for grasp in result])
    return result


def _select_grasps(rows, arrays, masks, ids, points, validator, object_names,
                   min_pregrasp_xy_m, diagnostics, require_all):
    original_masks = masks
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
    if diagnostics is not None:
        diagnostics.update(candidate_count=len(rows), min_pregrasp_xy_m=float(min_pregrasp_xy_m),
                           validation={str(i): dict(status="not_tested") for i in range(len(rows))})
        diagnostics["surface_matching"] = audit_visible_cups(rows[:, 13:16], arrays, original_masks,
                                                             ids, object_names=names)
        diagnostics["missing_surface_cups"] = [cup["object_name"] for cup in diagnostics["surface_matching"]["cups"]
                                                if not cup["accepted_count"]]
        # Record every cup before retaining the original first-missing-cup error.
        centers = rows[:, 13:16] @ transform[:3, :3].T + transform[:3, 3]
        for cup, point in zip(diagnostics["surface_matching"]["cups"], points):
            indices = np.asarray(cup["accepted_row_indices"], dtype=int)
            distances = np.linalg.norm(centers[indices] - point, axis=1)
            order = np.argsort(distances, kind="stable")
            diagnostics["candidate_order"].append(dict(object_name=cup["object_name"],
                keypoint_id=cup["keypoint_id"], row_indices=indices[order].tolist(),
                distances_m=distances[order].tolist()))
    if not len(rows):
        raise NoFeasibleGraspError("GraspNet returned no candidates")
    centers = rows[:, 13:16] @ transform[:3, :3].T + transform[:3, 3]
    ordered = []
    for mask, point, name in zip(masks, points, names):
        indices = np.flatnonzero(on_visible_cup(rows[:, 13:16], k, depth, mask))
        if not len(indices) and require_all:
            raise NoFeasibleGraspError(f"No candidate seed lies on measured visible surface of {name}")
        distances = np.linalg.norm(centers[indices] - point, axis=1)
        ordered.append(indices[np.argsort(distances, kind="stable")])
    if not any(map(len, ordered)):
        raise NoFeasibleGraspError("No candidate seed lies on measured visible surface of " + ", ".join(names))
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
                    if diagnostics is not None:
                        diagnostics["validation"][str(index)] = dict(status="testing", object_name=names[slot])
                    if (not np.isfinite(row).all() or row[3] <= 0 or np.linalg.det(rotation) <= 0
                            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)):
                        raise InvalidGraspError("Invalid GraspNet geometry")
                    if diagnostics is not None:
                        diagnostics["validator_call_order"].append(index)
                    result = dict(validator(centers[index].copy(), rotation.copy(), float(row[1]), float(row[3])))
                    for label in ("pregrasp_pose_world", "close_pose_world"):
                        pose = np.asarray(result[label], dtype=float)
                        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-4):
                            raise ValueError("Robot validator returned an invalid pose: " + label)
                        result[label] = pose.tolist()
                    if result.get("half_turn"):
                        rotation = rotation @ HALF_TURN
                    result.update(selected_index=index, center_world=centers[index].tolist(),
                                  rotation_world=rotation.tolist(), approach_world=rotation[:, 0].tolist(),
                                  width_m=float(row[1]), depth_m=float(row[3]), score=float(row[0]))
                    validated[index] = result
                    if diagnostics is not None:
                        diagnostics["validation"][str(index)].update(status="accepted")
                except InvalidGraspError as exc:
                    rejected[index] = str(exc)
                    if diagnostics is not None:
                        diagnostics["validation"][str(index)].update(status="rejected", reason=str(exc))
                    continue
                except Exception as exc:
                    if diagnostics is not None:
                        diagnostics["validation"][str(index)].update(status="error", reason=str(exc),
                                                                     error_type=type(exc).__name__)
                    raise
            yield validated[index]

    def separated(a, b):
        distance = np.linalg.norm(np.subtract(a["pregrasp_pose_world"][:2], b["pregrasp_pose_world"][:2]))
        accepted = distance > min_pregrasp_xy_m
        if diagnostics is not None:
            diagnostics["separation_checks"].append(dict(row_indices=[a["selected_index"], b["selected_index"]],
                                                        distance_xy_m=float(distance), accepted=bool(accepted)))
        return accepted

    selected = {slot: next(options(slot), None) for slot in range(count)}
    missing = [names[slot] for slot, grasp in selected.items() if grasp is None]
    if missing and (require_all or len(missing) == count):
        raise NoFeasibleGraspError("No feasible grasp for " + ", ".join(missing) + f"; rejected rows: {rejected}")
    selected = {slot: grasp for slot, grasp in selected.items() if grasp is not None}
    if any(not separated(a, b) for a, b in combinations(selected.values(), 2)):
        if diagnostics is not None:
            diagnostics["backtracking_started"] = True
        slots = list(selected)

        def fitting(slot, chosen):
            return (grasp for grasp in options(slot) if all(separated(grasp, other) for other in chosen.values()))

        def search(chosen):
            if len(chosen) == len(slots):
                return chosen
            slot = slots[len(chosen)]
            for grasp in fitting(slot, chosen):
                result = search({**chosen, slot: grasp})
                if result is not None:
                    return result
            return None
        selected = search({})
        if selected is None:
            if require_all:
                raise NoFeasibleGraspError("No mutually separated pregrasp XY regions for all cups")
            selected = {}
            for slot in slots:
                grasp = next(fitting(slot, selected), None)
                if grasp is not None:
                    selected[slot] = grasp
    return [dict(grasp, object_name=names[slot], keypoint_index=ids[slot], keypoint_world=points[slot].tolist(),
                 distance_m=float(np.linalg.norm(np.asarray(grasp["center_world"]) - points[slot])))
            for slot, grasp in selected.items()]
