"""Measured Franka adapter for the original planned RGB-D flower controller.

The held tube follows measured wrist FK between optical updates. Cup landmarks
remain in the base frame. Optical evidence keeps its capture clock and identity
separately from the servo ticks that consume those estimates.
"""
from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.tulip_control import LOCK_ALPHA, alpha
from ReKepLab.ReKep.tulip_rgbd_control import MAX_FRAME_AGE, RGBDTulipControl
from .hand_turn import turn_step

DEFAULT_INSERTION_SPEED = .005
# Transit height: the upright tip above the highest opening (baseline .085 m).
TRANSIT_MARGIN_M = .05
# After the hand closes: raise vertically to transit height, then stand the tube up.
READY_LIFT_SPEED = .01
READY_TURN_SPEED = .3
# The command waits while the measured wrist trails it by more than this.
READY_LEAD_M, READY_LEAD_RAD = .008, .06
READY_POSITION_TOLERANCE_M, READY_ANGLE_TOLERANCE_RAD = .005, np.deg2rad(2.)
SOURCE_COMMIT = "7f1d398"
CONTROLLER = "ReKepLab/ReKep/tulip_rgbd_control.py:RGBDTulipControl"


def _pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1.) > .01):
        raise ValueError("Insertion requires a finite measured EE xyz/xyzw pose")
    return pose.copy()


def _point_map(ids, points):
    ids = list(ids)
    points = np.asarray(points, dtype=float)
    if (not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
            or points.shape != (len(ids), 3)):
        raise ValueError("Insertion requires distinct IDs and matching 3D points")
    return dict(zip(ids, points))


def _observed(points, key):
    if type(key) is not int or key not in points or not np.isfinite(points[key]).all():
        raise ValueError(f"Insertion keypoint {key} is missing or not visible")
    return points[key].copy()


def _optional_point(points, key):
    return (points[key].copy() if type(key) is int and key in points
            and np.isfinite(points[key]).all() else None)


def _positive(value, name, maximum=1.):
    if type(value) not in (int, float) or not np.isfinite(value) or not 0. < value <= maximum:
        raise ValueError(f"Measured {name} must be finite and in (0, {maximum}] m")
    return float(value)


def _landmark_keys(by_id, keys):
    if (not isinstance(keys, list) or not keys or any(type(key) is not int for key in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError('A functional landmark requires one or more distinct existing keypoint IDs')
    if any(key not in by_id for key in keys):
        raise ValueError('A functional landmark ID is absent from the tracked observation')


def _landmark_mean(by_id, keys):
    _landmark_keys(by_id, keys)
    return np.mean([_observed(by_id, key) for key in keys], axis=0)


def _fit_partial_rim(layout, current, visible, sigma):
    """Locate the complete layout's center using corresponding visible sites."""
    if layout is None or np.count_nonzero(visible) < 3:
        return None
    before, after = layout[visible], current[visible]
    x, y = before-before.mean(axis=0), after-after.mean(axis=0)
    # At least two independent spatial directions must exceed the landmark
    # uncertainty. An almost straight arc cannot resolve a cup's tilt.
    for cloud in (x, y):
        spread = np.linalg.svd(cloud, compute_uv=False)/np.sqrt(len(cloud))
        if spread[1] <= max(2.*sigma, .08*spread[0]):
            return None
    left, _, right = np.linalg.svd(x.T @ y)
    if np.linalg.det(left @ right) < 0.:
        left[:, -1] *= -1.
    rotation = left @ right
    residual = np.linalg.norm(x @ rotation-y, axis=1)
    if residual.max() > 2.*sigma:
        return None
    center = (layout.mean(axis=0)-before.mean(axis=0)) @ rotation + after.mean(axis=0)
    return center, float(residual.max())


def locate_rim(keys, current, layout, prior_reference, frame_reference, sigma):
    """Return a cup center, its provenance, and which selected sites were observed."""
    visible = np.isfinite(current).all(axis=1)
    if visible.all():
        reference = dict(frame_reference, method='arithmetic_mean_xyz',
                         layout_frame_id=frame_reference['frame_id'],
                         layout_captured_at=frame_reference['captured_at'], visible_keypoint_ids=list(keys))
        return current.mean(axis=0), reference, visible
    fit = _fit_partial_rim(layout, current, visible, sigma)
    if fit is None:
        return None
    center, residual = fit
    prior = prior_reference or {}
    reference = dict(frame_reference, method='rigid_fit_visible_keypoints',
                     layout_frame_id=prior.get('layout_frame_id', prior.get('frame_id')),
                     layout_captured_at=prior.get('layout_captured_at', prior.get('captured_at')),
                     visible_keypoint_ids=[key for key, seen in zip(keys, visible) if seen],
                     max_fit_residual_m=residual)
    return center, reference, visible


def seat_in_pads(points, tip, top, pads, jaw):
    """Move a tube observed before closing to where the closed flat pads hold it.

    Parallel pads turn a tube until it lies flat against both and center it
    between them. Only its direction along ``jaw`` is corrected; its turn within
    the pad plane and the held place along the tube stay as observed.
    ``pads`` is the point between the fingertips and ``jaw`` the closing axis.
    """
    points, tip, top = (np.asarray(value, dtype=float) for value in (points, tip, top))
    jaw = np.asarray(jaw, dtype=float)/np.linalg.norm(jaw)
    axis = (top-tip)/np.linalg.norm(top-tip)
    along = float(axis @ jaw)
    flat = axis-along*jaw
    size = np.linalg.norm(flat)
    if size < 1e-6:  # Held end-on: the pads do not define a direction.
        return points.copy()
    pivot = tip+((pads-tip) @ axis)*axis
    # Shortest turn from the observed axis onto the pad plane.
    turn = np.cross(axis, flat/size)
    if np.linalg.norm(turn) > 0.:
        turn *= np.arctan2(abs(along), size)/np.linalg.norm(turn)
    return pivot-((pivot-pads) @ jaw)*jaw+Rotation.from_rotvec(turn).apply(points-pivot)


def _tube_bindings(tube):
    tip = tube.get('tip_keypoint_id')
    top = tube.get('top_keypoint_id')
    return dict(
        tip=dict(keypoint_id=tube['axis_toward_tip_keypoint_id'] if tip is None else tip,
                 role_source='axis_reference_fallback' if tip is None else 'selected_endpoint_reference'),
        top=dict(keypoint_id=tube['axis_from_keypoint_id'] if top is None else top,
                 role_source='axis_reference_fallback' if top is None else 'selected_endpoint_reference'))


def build_scene(roles, ids, points, measured_pose, camera_right, geometry=None, *, handoff_cup_references=None):
    """Bind the VLM-selected functional keypoints, without physical shape certification."""
    geometry = deepcopy(geometry or {})
    pose = _pose(measured_pose)
    by_id = _point_map(ids, points)
    tube = roles['tube']
    bindings = _tube_bindings(tube)
    bottom = _observed(by_id, bindings['tip']['keypoint_id'])
    top = _observed(by_id, bindings['top']['keypoint_id'])
    span = float(np.linalg.norm(top-bottom))
    if span <= 1e-9:
        raise ValueError('Tube reference axis must be nonzero')
    cups = roles['cups']
    if not isinstance(cups, list) or not cups:
        raise ValueError('At least one insertion target is required')
    names = [cup['object_name'] for cup in cups]
    if len(set(names)) != len(names):
        raise ValueError('Insertion target identities must be distinct')
    mouths, bases, floor_sources, landmark_bindings = [], [], [], []
    cache = geometry.get('observed_floor_cache', {})
    for cup in cups:
        _landmark_keys(by_id, cup['floor_keypoint_ids'])
        keys = cup['mouth_keypoint_ids']
        _landmark_keys(by_id, keys)
        layout = np.array([by_id[key] for key in keys])
        complete = np.isfinite(layout).all()
        if handoff_cup_references is None:
            mouth = _landmark_mean(by_id, keys)
        else:
            # The last fully measured layout can predate a partial rigid fit.
            # Its measured coordinates and the latest fitted center stay separate.
            mouth = np.asarray(handoff_cup_references[cup['object_name']]['center'], dtype=float)
            if mouth.shape != (3,) or not np.isfinite(mouth).all():
                raise ValueError('Handoff needs a finite estimated cup mouth')
        prior = cache.get(cup['object_name']) if isinstance(cache, dict) else None
        floor, floor_source = None, 'unknown'
        if handoff_cup_references is None:
            try:
                floor = _landmark_mean(by_id, cup['floor_keypoint_ids'])
                floor_source = 'keypoint_estimate'
            except ValueError:
                if prior is None:
                    raise
        # Handoff coordinates may combine several source frames. Only an
        # identified floor observation can supply its XYZ in this case.
        if floor is None and prior is not None:
            old_mouth = np.asarray(prior['rim'], dtype=float)
            old_floor = np.asarray(prior['xyz'], dtype=float)
            if (old_mouth.shape == (3,) and old_floor.shape == (3,)
                    and np.isfinite(old_mouth).all() and np.isfinite(old_floor).all()
                    and np.linalg.norm(mouth-old_mouth) <= .005):
                floor, floor_source = old_floor, 'cached_keypoint_estimate'
            elif handoff_cup_references is None:
                raise ValueError('Current target landmark does not match its cached observation')
        mouths.append(mouth.tolist())
        bases.append(floor.tolist() if floor is not None else [None, None, None])
        floor_sources.append(floor_source)
        landmark_bindings.append(dict(object_name=cup['object_name'],
            mouth_keypoint_ids=list(keys), mouth_observed_points=layout.tolist() if complete else None,
            floor_keypoint_ids=list(cup['floor_keypoint_ids']), method='arithmetic_mean_xyz',
            semantic_role_verified=False))
    right = np.asarray(camera_right, dtype=float)
    if right.shape != (3,) or not np.isfinite(right).all() or np.linalg.norm(right[:2]) < 1e-8:
        raise ValueError('Insertion joystick mapping needs a finite horizontal camera-right axis')
    rotation = Rotation.from_quat(pose[3:])
    tube_ids = list(dict.fromkeys([tube['axis_from_keypoint_id'], tube['axis_toward_tip_keypoint_id'],
                                  tube['grasp_keypoint_id'], bindings['tip']['keypoint_id'], bindings['top']['keypoint_id']]))
    observed_tube = {str(key): rotation.inv().apply(by_id[key]-pose[:3]).tolist()
                     for key in tube_ids if type(key) is int and key in by_id and np.isfinite(by_id[key]).all()}
    local_ends = rotation.inv().apply(np.array([bottom, top])-pose[:3])
    sigma = _positive(geometry.get('keypoint_sigma_m', .002), 'keypoint_sigma_m', .02)
    return dict(controller=CONTROLLER, source_commit=SOURCE_COMMIT,
                stem_bottom=bottom.tolist(), stem_top=top.tolist(), tcp_pose=pose.tolist(),
                mouths=mouths, bases=bases, camera_right_world=right.tolist(),
                tracked_ids=list(ids), roles=deepcopy(roles), tube_in_ee_m=observed_tube,
                tube_ends_in_ee_m=local_ends.tolist(), stem_bottom_in_ee_m=local_ends[0].tolist(),
                stem_top_in_ee_m=local_ends[1].tolist(), cups=deepcopy(cups),
                tube_landmark_bindings=bindings, landmark_bindings=landmark_bindings,
                tube_radius_m=None, tube_length_m=span, tube_length_semantics='reference_point_separation',
                cup_inner_depths_m=[m[2]-b[2] if b[2] is not None else None for m, b in zip(mouths, bases)],
                floor_sources=floor_sources, tip_source=bindings['tip']['role_source'],
                length_source='selected_reference_separation_not_physical_dimension',
                keypoint_sigma_m=sigma, uncertainty_source='configured_estimate_not_independent_accuracy_validation',
                point_semantics='VLM-selected functional keypoints; physical endpoint/mouth/floor roles are not certified',
                geometry_policy='functional_keypoint_estimate', semantic_role_verified=False,
                insertion_target=dict(mode='functional_keypoint_estimate', floor_clearance_m=.022,
                                      base_is_measured_floor=False, anchor_is_exact_centerline=False),
                physical_contacts_measured=False, start_from_support=False, check_grasp=False,
                grasp_verification='operator_observation', grasp_release_automatic=False, requires_lb=False,
                geometry=geometry)


def _stand_up(rotation, local_ends):
    """Shortest world rotation that brings the tip-to-top axis to world up."""
    axis = rotation.apply(local_ends[1]-local_ends[0])
    axis /= np.linalg.norm(axis)
    turn = np.cross(axis, [0., 0., 1.])
    size = np.linalg.norm(turn)
    if size < 1e-9:
        return np.zeros(3) if axis[2] > 0. else np.array([np.pi, 0., 0.])
    return turn/size*np.arctan2(size, axis[2])


def _pose_error(measured, target):
    return (float(np.linalg.norm(measured[:3]-target[:3])),
            float((Rotation.from_quat(measured[3:])*Rotation.from_quat(target[3:]).inv()).magnitude()))


class InsertionControl:
    """Supply real-frame packets to RGBDTulipControl without a second control policy."""
    def __init__(self, scene, lower, upper, speed=DEFAULT_INSERTION_SPEED, *, auto_ready=False):
        # auto_ready raises and stands up the held tube before the stick takes over.
        self.ready_stage = 'lift' if auto_ready else None
        self._upper_z = float(upper[2])
        if scene.get('controller') != CONTROLLER:
            raise ValueError('Insertion scene must identify the original planned RGB-D controller')
        if not np.isfinite(speed) or not 0. < speed <= .14:
            raise ValueError('Insertion cursor speed must be in (0, .14] m/s')
        self.scene = deepcopy(scene)
        self.roles = scene['roles']
        self.ids = list(scene['tracked_ids'])
        self.mouths = np.array(scene['mouths'], dtype=float)
        self.bases = np.array(scene['bases'], dtype=float)
        self.landmark_bindings = deepcopy(scene['landmark_bindings'])
        self.last_packet = None
        self.last_frame, self.last_stamp = scene.get('frame_id'), scene.get('captured_at')
        reference = dict(frame_id=self.last_frame, captured_at=self.last_stamp)
        self.local_ends = np.array(scene['tube_ends_in_ee_m'], dtype=float)
        tube_ref = scene.get('tube_reference', reference)
        refs = tube_ref.get('endpoint_references', [tube_ref, tube_ref])
        if len(refs) != 2:
            raise ValueError('Insertion attachment requires both endpoint reference records')
        self.end_references = [
            dict(frame_id=ref.get('frame_id'), captured_at=ref.get('captured_at'),
                 source=ref.get('source', scene.get('handoff_anchor_source', 'grasp_rgbd')))
            for ref in refs]
        self.mouth_references, self.mouth_layouts = [], []
        for cup, binding in zip(scene['cups'], self.landmark_bindings):
            cup_ref = scene.get('cup_references', {}).get(cup['object_name'], reference)
            ref = dict(cup_ref)
            ref.setdefault('method', 'arithmetic_mean_xyz')
            ref.setdefault('layout_frame_id', cup_ref.get('frame_id'))
            ref.setdefault('layout_captured_at', cup_ref.get('captured_at'))
            ref.setdefault('visible_keypoint_ids', list(cup['mouth_keypoint_ids']))
            self.mouth_references.append(ref)
            layout = binding.get('mouth_observed_points')
            self.mouth_layouts.append(None if layout is None else np.asarray(layout, dtype=float))
        self.static_floors = {}
        self.core = RGBDTulipControl(
            scene['tcp_pose'], scene['camera_right_world'],
            dict(bounds_min=list(lower), bounds_max=list(upper)),
            [cup['weight'] for cup in scene['cups']],
            held_color='tube_01', vase_ids=[cup['object_name'] for cup in scene['cups']],
            wait_for_reacquisition=True, manual_occlusion=True, stick_speed_mps=float(speed),
            start_from_support=False, check_grasp=False, yaw_offsets_deg=np.zeros(len(self.mouths)),
            require_observed_floor=True, allow_frame_gaps=True, min_axis_length_m=1e-8,
            paper_goal_belief=True, transit_margin_m=TRANSIT_MARGIN_M)
        self._load_observed_floor_cache(scene)
        # A floor directly observed in the handoff frame supersedes older
        # observations. A numeric inner-depth override is never an RGB-D cache.
        frame, captured_at = scene.get('frame_id'), scene.get('captured_at')
        if (type(frame) is int and frame >= 1 and type(captured_at) in (int, float)
                and np.isfinite(captured_at) and captured_at >= 0.):
            for index, cup in enumerate(scene['cups']):
                if scene['floor_sources'][index] == 'keypoint_estimate':
                    self.static_floors[cup['object_name']] = dict(
                        xyz=self.bases[index].copy(), frame=frame, rim=self.mouths[index].copy(),
                        captured_at=float(captured_at), rim_layout=self.mouth_layouts[index])

    def _load_observed_floor_cache(self, scene):
        cache = scene.get('geometry', {}).get('observed_floor_cache', {})
        if not isinstance(cache, dict):
            raise ValueError('Observed floor cache must map stable cup names to real observations')
        names = [cup['object_name'] for cup in scene['cups']]
        if any(name not in names for name in cache):
            raise ValueError('Observed floor cache refers to an unknown stable cup identity')
        for name, item in cache.items():
            if not isinstance(item, dict) or not {'xyz', 'rim', 'frame', 'captured_at'} <= set(item):
                raise ValueError('Observed floor cache is missing its measured geometry or frame provenance')
            xyz, rim = np.asarray(item['xyz'], dtype=float), np.asarray(item['rim'], dtype=float)
            frame, stamp = item['frame'], item['captured_at']
            handoff_frame, handoff_stamp = scene.get('frame_id'), scene.get('captured_at')
            if (xyz.shape != (3,) or rim.shape != (3,) or not np.isfinite(xyz).all()
                    or not np.isfinite(rim).all()):
                raise ValueError('Observed floor cache has invalid measured floor/rim geometry')
            if (type(frame) is not int or frame < 1 or type(handoff_frame) is not int
                    or handoff_frame < frame or type(stamp) not in (int, float)
                    or type(handoff_stamp) not in (int, float)
                    or not np.isfinite([stamp, handoff_stamp]).all() or stamp < 0
                    or stamp > handoff_stamp
                    or (frame < handoff_frame and stamp >= handoff_stamp)
                    or (frame == handoff_frame and stamp != handoff_stamp)):
                raise ValueError('Observed floor cache frame/time conflicts with the handoff observation')
            slot = names.index(name)
            keys = scene['cups'][slot]['mouth_keypoint_ids']
            current_layout = self.mouth_layouts[slot]
            layout = current_layout  # Legacy cache records contain only the rim center.
            if item.get('rim_layout') is not None:
                layout = np.asarray(item['rim_layout'], dtype=float)
                if (item.get('rim_keypoint_ids', keys) != keys or layout.shape != (len(keys), 3)
                        or not np.isfinite(layout).all() or np.linalg.norm(layout.mean(axis=0)-rim) > .005):
                    raise ValueError('Observed floor cache has invalid same-ID rim layout')
                layout_frame = self.mouth_references[slot].get('layout_frame_id')
                if (current_layout is not None and layout_frame is not None and layout_frame > frame
                        and np.any(np.linalg.norm(current_layout-layout, axis=1) > .005)):
                    continue
            if np.linalg.norm(self.mouths[slot]-rim) <= .005:
                self.static_floors[name] = dict(xyz=xyz.copy(), rim=rim.copy(), frame=frame,
                                                captured_at=float(stamp),
                                                rim_layout=layout.copy() if layout is not None else None)

    @property
    def pose(self):
        return self.core.pose.copy()

    @property
    def beliefs(self):
        return self.core.confidence.copy()

    @property
    def selected(self):
        return self.core.active

    def _site(self, point, source='rgbd', **extra):
        if point is None:
            return dict(source='unknown')
        return dict(xyz=np.asarray(point).tolist(), source=source,
                    sigma_m=self.scene['keypoint_sigma_m'], **extra)

    def held_endpoints(self, measured_pose):
        pose = _pose(measured_pose)
        return pose[:3] + Rotation.from_quat(pose[3:]).apply(self.local_ends)

    def _observe(self, ids, points, frame, paired_pose, now):
        """Apply a new capture once. A moving tube also needs a capture-paired wrist."""
        if list(ids) != self.ids:
            raise ValueError('Insertion tracking identities changed')
        by_id = _point_map(ids, points)
        index, stamp = frame['frame_id'], float(frame['captured_at'])
        if type(index) is not int or index < 0 or not np.isfinite(stamp) or not 0. <= stamp <= now:
            raise ValueError('Invalid insertion frame time or identity')
        closed_at = self.scene.get('confirmed_at')
        if ((closed_at is not None and stamp <= closed_at)
                or (self.last_frame is not None and index <= self.last_frame)
                or (self.last_stamp is not None and stamp <= self.last_stamp)):
            return None
        reference = dict(frame_id=index, captured_at=stamp)
        keys = self.scene['tube_landmark_bindings']
        observed = [_optional_point(by_id, keys[end]['keypoint_id']) for end in ('tip', 'top')]
        paired_stamp = frame.get('paired_robot_received_at')
        paired = (paired_pose is not None and isinstance(paired_stamp, (int, float))
                  and np.isfinite(paired_stamp) and abs(paired_stamp-stamp) <= .05)
        captured_pose = _pose(paired_pose) if paired else None
        if paired:
            inverse = Rotation.from_quat(captured_pose[3:]).inv()
            local = self.local_ends.copy()
            for i, point in enumerate(observed):
                if point is not None:
                    local[i] = inverse.apply(point-captured_pose[:3])
            if np.linalg.norm(local[1]-local[0]) > 1e-9:
                self.local_ends = local
                for i, point in enumerate(observed):
                    if point is not None:
                        self.end_references[i] = dict(**reference, source='paired_rgbd')
            else:
                observed = [None, None]

        visible_mouths, fitted_mouths, visible_floors = set(), set(), set()
        for slot, cup in enumerate(self.scene['cups']):
            name = cup['object_name']
            keys = cup['mouth_keypoint_ids']
            current = np.array([by_id[key] for key in keys])
            layout = self.mouth_layouts[slot]
            located = locate_rim(keys, current, layout, self.mouth_references[slot], reference,
                                 self.scene['keypoint_sigma_m'])
            if located is None:
                continue
            center, mouth_reference, visible = located
            if visible.all():
                visible_mouths.add(name)
                self.mouth_layouts[slot] = current.copy()
            else:
                fitted_mouths.add(name)
            if np.linalg.norm(center-self.mouths[slot]) > .005:
                self.core.invalidate_target_evidence()
            self.mouths[slot] = center
            self.mouth_references[slot] = mouth_reference
            prior = self.static_floors.get(name)
            if prior is not None:
                # A tilt about the opening may leave its center almost fixed.
                # Compare only same-ID observed positions, never fitted hidden sites.
                floor_layout = prior.get('rim_layout', layout)
                sites_moved = (floor_layout is not None and
                               np.any(np.linalg.norm(current[visible]-floor_layout[visible], axis=1) > .005))
            if prior is not None and (sites_moved or np.linalg.norm(center-prior['rim']) > .005):
                del self.static_floors[name]
                self.bases[slot] = np.nan
                self.core.invalidate_target_evidence()
            if name not in visible_mouths:
                # A partial fit supplies the target center only.
                continue
            try:
                floor = _landmark_mean(by_id, cup['floor_keypoint_ids'])
            except ValueError:
                continue
            visible_floors.add(name)
            self.bases[slot] = floor
            self.static_floors[name] = dict(xyz=floor, frame=index, rim=center, captured_at=stamp,
                                           rim_layout=current.copy())
        self.last_frame, self.last_stamp = index, stamp
        return dict(ends=observed, paired_pose=captured_pose, paired_stamp=paired_stamp,
                    mouths=visible_mouths, fitted_mouths=fitted_mouths, floors=visible_floors,
                    fresh=now-stamp <= MAX_FRAME_AGE)

    def _packet(self, measured, now, update):
        fresh = update is not None and update['fresh']
        paired = update['paired_pose'] if update is not None else None
        # A fast image can still precede a wrist motion. Transport an observed
        # endpoint through wrist coordinates; only use its raw world position
        # directly while both measured wrist poses agree within handoff tolerance.
        distance, angle = _pose_error(measured, paired) if paired is not None else (np.inf, np.inf)
        direct_view = fresh and distance <= .003 and angle <= .02
        held = self.held_endpoints(measured)
        endpoints = []
        for i, end in enumerate(('tip', 'top')):
            binding = self.scene['tube_landmark_bindings'][end]
            direct = direct_view and update['ends'][i] is not None
            point = update['ends'][i] if direct else held[i]
            site = self._site(point, 'rgbd' if direct else 'wrist_fk', role_source=binding['role_source'],
                              reference=self.end_references[i].copy())
            endpoints.append(site)
        tip, top = endpoints
        extent_seen = all(site['source'] == 'rgbd' for site in endpoints)
        lowest = min(endpoints, key=lambda site: site['xyz'][2])
        flower = dict(tip=tip, top=top,
                      lowest=self._site(lowest['xyz'], 'rgbd_extent_estimate' if extent_seen else 'wrist_fk',
                                        method='endpoint_lowest', semantic_role_verified=False),
                      visual_support=extent_seen, visible_extent_valid=extent_seen,
                      semantic_role_verified=False, geometry_policy='functional_keypoint_estimate')
        packet = dict(attached_guidance=True, tube_ends_in_wrist=self.local_ends.tolist(),
                      frame_valid=bool(fresh), intervening_servo_tick=update is None,
                      frame_index=self.last_frame, frame_time_s=self.last_stamp, control_time_s=now,
                      flowers={'tube_01': flower}, vases={}, relative_depth={},
                      measured_tcp_pose=measured.tolist(),
                      paired_robot_received_at=update['paired_stamp'] if paired is not None else None,
                      paired_tcp_pose=paired.tolist() if paired is not None else None,
                      uncertainty_source=self.scene['uncertainty_source'], physical_contacts_measured=False,
                      grasp_identity_verified=False, semantic_role_verified=False,
                      geometry_policy='functional_keypoint_estimate')
        margin = 4.*self.scene['keypoint_sigma_m']
        for slot, cup in enumerate(self.scene['cups']):
            name = cup['object_name']
            center = self.mouths[slot]
            rim_seen = fresh and name in update['mouths']
            source = 'rgbd' if rim_seen else 'static_rgbd'
            if fresh and name in update['fitted_mouths']:
                source = 'rgbd_rigid_fit'
            rim_ref = self.mouth_references[slot]
            rim = self._site(center, source, keypoint_ids=list(cup['mouth_keypoint_ids']),
                             reference=rim_ref.copy(), method=rim_ref['method'], semantic_role_verified=False)
            floor = self._site(None)
            prior = self.static_floors.get(name)
            if prior is not None:
                source = 'rgbd' if fresh and name in update['floors'] else 'static_rgbd'
                floor = self._site(prior['xyz'], source, observed_frame=prior['frame'],
                                   observed_captured_at=prior['captured_at'], semantic_role_verified=False)
            if rim_seen and extent_seen:
                depth = float(center[2]-tip['xyz'][2])
                packet['relative_depth'][name] = dict(flower='tube_01', estimate_m=depth,
                    interval_m=[depth-margin, depth+margin], geometry_pair_valid=True)
                if prior is not None:
                    gap = float(tip['xyz'][2]-prior['xyz'][2])
                    floor['tip_gap'] = dict(flower='tube_01', estimate_m=gap,
                        interval_m=[gap-margin, gap+margin], geometry_pair_valid=True,
                        floor_source=floor['source'], rim_reobserved=True,
                        floor_observed_frame=prior['frame'], floor_observed_captured_at=prior['captured_at'])
            packet['vases'][name] = dict(rim=rim, floor=floor, semantic_role_verified=False)
        return packet

    def _get_ready(self, measured, dt):
        """Advance the automatic lift or turn; the wrist never moves sideways.

        The lift ends where the upright tip will sit at transit height, so the
        turn in place cannot swing the tip below it. The cursor starts at the
        upright tip afterwards, because the core initializes on its first step.
        """
        command = self.core.pose
        rotation = Rotation.from_quat(command[3:])
        turn = _stand_up(rotation, self.local_ends)
        lag, lag_angle = _pose_error(measured, command)
        following = lag <= READY_LEAD_M and lag_angle <= READY_LEAD_RAD
        if self.ready_stage == 'lift':
            tip_offset = (Rotation.from_rotvec(turn)*rotation).apply(self.local_ends[0])[2]
            goal = self.mouths[:, 2].max()+TRANSIT_MARGIN_M-tip_offset
            if goal > self._upper_z:
                return 'Transit height is outside the workspace; holding. B recomputes grasps'
            remaining = goal-command[2]
            if remaining > 1e-6:
                if following:
                    command[2] += min(remaining, READY_LIFT_SPEED*dt)
            elif lag <= READY_POSITION_TOLERANCE_M:
                self.ready_stage = 'upright'
            return 'Automatic lift to transit height; B stops'
        angle = np.linalg.norm(turn)
        if angle > 1e-4:
            if following:
                step = Rotation.from_rotvec(turn*min(1., READY_TURN_SPEED*dt/angle))
                command[3:] = (step*rotation).as_quat()
        if angle <= np.deg2rad(.5) and lag <= READY_POSITION_TOLERANCE_M and lag_angle <= READY_ANGLE_TOLERANCE_RAD:
            self.ready_stage = None
            return 'Tube upright at transit height; center stick, then steer'
        return 'Automatic turn to upright; B stops'

    def _turn_hand(self, stick, dt, joints, flange_to_ee):
        """Turn the hand about the upright tube while steering far from every opening.

        The tube locks only its own axis. The turn fades out and stays fixed
        once insertion begins, and it stops with the stick.
        """
        core = self.core
        if core.phase != 'transit' or core.hold_reason is not None:
            return
        distance = core.stick_speed_mps*dt*min(1., np.linalg.norm(np.clip(stick, -1., 1.)))
        nearest = np.linalg.norm(core.u-self.mouths[:, :2], axis=1).min()
        distance *= max(0., 1.-alpha(nearest)/LOCK_ALPHA)
        if distance:
            core.yaw_offsets_deg += np.degrees(turn_step(joints, flange_to_ee, self.local_ends[0], distance))

    def step(self, stick, dt, measured_pose, *, now=None, points=None, ids=None, frame_metadata=None, paired_pose=None,
             joints=None, flange_to_ee=None):
        measured = _pose(measured_pose)
        stick = np.asarray(stick, dtype=float)
        if stick.shape != (2,) or not np.isfinite(stick).all() or not np.isfinite(dt) or not 0. < dt <= .1:
            raise ValueError('Insertion requires finite 2D input and a control period in (0, .1] s')
        distance, angle = _pose_error(measured, self.pose)
        if distance > .02 or angle > .12:
            raise ValueError(f'Robot has not followed insertion command: {distance*1000:.1f} mm, {angle:.3f} rad')
        if now is None:
            now = frame_metadata['control_time_s'] if frame_metadata is not None else time.monotonic()
        if not np.isfinite(now):
            raise ValueError('Insertion requires a finite servo time')
        warning, update = None, None
        if frame_metadata is not None and points is not None:
            try:
                update = self._observe(ids, points, frame_metadata, paired_pose, now)
            except (ValueError, KeyError, TypeError) as exc:
                warning = str(exc)
        packet = self._packet(measured, now, update)
        self.last_packet = packet
        if self.ready_stage is not None:
            note = self._get_ready(measured, dt)
            return dict(pose=self.pose, phase=self.ready_stage or self.core.phase, selected=None,
                        confidence=self.beliefs, confidence_source='eq2_vlm_prior_proximity_progress',
                        gripper=None, warning=warning or note, tip_command=None, geometry_cached=True,
                        guidance_source='automatic', controller_status='AUTOMATIC', controller_result=None,
                        observation=packet, frame_consumed=update is not None,
                        ready_finished=self.ready_stage is None,
                        motion_clock_policy='bounded_measured_wrist_servo_ticks_no_catchup')
        self.core.step_attached(packet, measured, stick, dt)
        if joints is not None:
            self._turn_hand(stick, dt, joints, flange_to_ee)
        target = self.core.tip_command
        return dict(pose=self.pose, phase=self.core.phase, selected=self.selected, confidence=self.beliefs,
                    confidence_source='eq2_vlm_prior_proximity_progress',
                    gripper=None, warning=warning or self.core.hold_reason or self.core.reason,
                    tip_command=None if target is None else target.copy(),
                    geometry_cached=not packet['flowers']['tube_01']['visible_extent_valid']
                                    or any(v['rim']['source'] != 'rgbd' for v in packet['vases'].values()),
                    guidance_source=self.core.guidance_source, controller_status=self.core.status,
                    controller_result=self.core.result, observation=packet, frame_consumed=update is not None,
                    motion_clock_policy='bounded_measured_wrist_servo_ticks_no_catchup')
