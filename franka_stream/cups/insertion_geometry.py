"""Estimate visible tube geometry from one bound RGB-D observation.

Surface keypoints do not establish a cylinder's centreline. The radial estimate
therefore uses the full observed line-to-surface distance, never half of it, and
records its uncertainty. Missing physical endpoints never become an invented
length. No hardware, model weights or command interfaces are imported here.
"""
import numpy as np

from .grasp_selection import _inputs


MINIMUM_DEPTH_PIXELS = 50
DEPTH_ALLOWANCE_M = .002


def estimate_tube_geometry(sample, roles, ids):
    """Return observed endpoint length and conservative *visible* radial extent.

    ``sample`` is the complete same-frame tracking observation, not the tube-only
    GraspNet slice. ``tip_keypoint_id`` / ``top_keypoint_id`` can be null or
    currently occluded; the shaft anchors then define only a radius reference.
    This is not a certified upper bound for unseen parts of the real tube.
    """
    ids = list(ids)
    if (not ids or any(type(key) is not int for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Tube geometry needs distinct original tracking IDs")
    points_source = 'raw_points' if 'raw_points' in sample else 'points'
    points = np.asarray(sample[points_source], dtype=float)
    masks = np.asarray(sample['masks'])
    if points.shape != (len(ids), 3) or masks.ndim != 3 or len(masks) != len(ids):
        raise ValueError("Tube geometry points and masks must match all tracked IDs")
    if 'ids' in sample and list(sample['ids']) != ids:
        raise ValueError("Tube geometry tracking IDs do not match the observation")
    frame = sample['frame']
    frame_id, captured_at = frame['frame_id'], float(frame['captured_at'])
    if type(frame_id) is not int or frame_id < 0 or not np.isfinite(captured_at):
        raise ValueError("Tube geometry requires a named RGB-D frame and capture time")
    by_id = dict(zip(ids, points))
    tube = roles['tube']

    def observed(key):
        if key is None:
            return None
        if type(key) is not int or key not in by_id:
            raise ValueError("Tube geometry role is absent from tracked IDs")
        point = by_id[key]
        return point if np.isfinite(point).all() else None

    tip_key, top_key = tube.get('tip_keypoint_id'), tube.get('top_keypoint_id')
    tip, top = observed(tip_key), observed(top_key)
    endpoints_visible = tip is not None and top is not None
    if endpoints_visible:
        start, end = tip, top
        line_ids = [tip_key, top_key]
        axis_source = 'observed_physical_endpoint_chord'
    else:
        line_ids = [tube['axis_toward_tip_keypoint_id'], tube['axis_from_keypoint_id']]
        start, end = (observed(key) for key in line_ids)
        axis_source = 'observed_shaft_anchor_line'
    if start is None or end is None:
        raise ValueError("Need two visible tube anchors to estimate radial extent")
    line = end - start
    span = float(np.linalg.norm(line))
    if not np.isfinite(span) or span < .04:
        raise ValueError("Tube geometry axis observations must span at least 4 cm")
    axis = line / span

    grasp_key = tube['grasp_keypoint_id']
    if type(grasp_key) is not int or grasp_key not in by_id:
        raise ValueError("Tube grasp mask is absent from the tracked observation")
    mask = masks[ids.index(grasp_key)]
    depth, intrinsic, transform, selected = _inputs(frame['arrays'], mask[None])
    valid = selected[0] & np.isfinite(depth) & (depth > 0)
    row, col = np.nonzero(valid)
    if len(row) < MINIMUM_DEPTH_PIXELS:
        raise ValueError("Tube mask needs at least 50 valid measured depth pixels")
    z = depth[row, col].astype(float)
    optical = np.column_stack(((col-intrinsic[0, 2])*z/intrinsic[0, 0],
                               (row-intrinsic[1, 2])*z/intrinsic[1, 1], z))
    # Same optical Z / calibrated rigid-transform convention as world_points.
    cloud = optical @ transform[:3, :3].T + transform[:3, 3]
    delta = cloud-start
    axial = delta @ axis
    radial = np.linalg.norm(delta-axial[:, None]*axis, axis=1)
    axial_extent = float(np.diff(np.percentile(axial, [5, 95]))[0])
    if axial_extent < .03:
        raise ValueError("Tube mask does not contain enough measured shaft extent")
    radial_95 = float(np.percentile(radial, 95))
    if not np.isfinite(radial_95) or radial_95 < .0005:
        raise ValueError("Tube mask does not resolve a measurable radial extent")
    estimate = radial_95 + DEPTH_ALLOWANCE_M
    if not .001 <= estimate <= .05:
        raise ValueError(f"Tube visible radius estimate outside 1–50 mm: {estimate:.6f} m")
    return dict(
        tube_radius_m=estimate, radius_upper_estimate_m=estimate,
        tube_length_m=span if endpoints_visible else None,
        frame_id=frame_id, captured_at=captured_at, coordinate_frame='robot_base',
        geometry_source='same_frame_rgbd_whole_tube_mask_and_observed_keypoints',
        keypoint_observation_source=points_source,
        mask_id=tube['mask_id'], axis_keypoint_ids=line_ids,
        axis_source=axis_source, axis_reference_base_m=[start.tolist(), end.tolist()],
        length_source='observed_physical_endpoint_chord' if endpoints_visible else 'unobserved',
        endpoints_visible=bool(endpoints_visible),
        valid_depth_pixels=int(len(row)), radial_percentile=95,
        radial_distance_p95_m=radial_95, depth_allowance_m=DEPTH_ALLOWANCE_M,
        observed_axial_extent_p05_p95_m=axial_extent,
        radius_is_certified_upper_bound=False, axis_is_verified_centerline=False,
        physical_dimensions_verified=False,
        uncertainty='Surface-reference offset is retained in the radial estimate. A partial or occluded '
                    'mask can miss the outer circumference; endpoint chord is not a calibrated tube length.',
    )
