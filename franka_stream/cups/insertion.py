"""Measured Franka adapter for the original planned RGB-D flower controller.

Only observed packets and paired measured EE poses cross this boundary. Repeated
camera frames do not advance the controller. Missing landmarks remain missing;
any later rigid-body continuation is the original core's labelled manual_fk mode.
"""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from ReKepLab.ReKep.tulip_rgbd_control import RGBDTulipControl
from pencil_mugs_geometry import circle_from_rim

DEFAULT_INSERTION_SPEED = .005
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


def _openings(cups, by_id):
    if not isinstance(cups, list) or not cups:
        raise ValueError("At least one insertion cup is required")
    names = [cup["object_name"] for cup in cups]
    if len(set(names)) != len(names):
        raise ValueError("Insertion cup identities must be distinct")
    records = []
    for cup in cups:
        keys = cup["opening_keypoint_ids"]
        if len(keys) < 3 or len(set(keys)) != len(keys):
            raise ValueError("Each opening needs at least three distinct rim keypoints")
        records.append(circle_from_rim([_observed(by_id, key) for key in keys]))
    return np.array([record["center_base_m"] for record in records]), records


def build_scene(roles, ids, points, measured_pose, camera_right, geometry=None):
    """Bind visible tube ends and opening geometry without inventing an inner floor."""
    geometry = deepcopy(geometry or {})
    radius = _positive(geometry.get("tube_radius_m"), "tube_radius_m", .1)
    pose = _pose(measured_pose)
    by_id = _point_map(ids, points)
    tube = roles["tube"]
    bottom = _optional_point(by_id, tube.get("tip_keypoint_id"))
    observed_top = _optional_point(by_id, tube.get("top_keypoint_id"))
    if bottom is not None and observed_top is not None:
        axis = observed_top-bottom
        length = float(np.linalg.norm(axis))
        length_source = "observed_end_separation"
    else:
        shaft_bottom = _observed(by_id, tube["axis_toward_tip_keypoint_id"])
        shaft_top = _observed(by_id, tube["axis_from_keypoint_id"])
        axis = shaft_top-shaft_bottom
        length = geometry.get("tube_length_m")
        length_source = "previously_measured_tube_length"
    if np.linalg.norm(axis) < .04:
        raise ValueError("Observed tube axis requires two points at least 4 cm apart")
    axis /= np.linalg.norm(axis)
    length = _positive(length, "tube_length_m (hidden end requires a previous measurement)", 1.)
    if length <= .04:
        raise ValueError("Tube length must exceed 4 cm")
    if bottom is None:
        if observed_top is None:
            raise ValueError("Tube physical ends are not visible; cannot bind a held tube to the EE")
        bottom = observed_top-length*axis
        tip_source = "visible_opposite_end_plus_measured_length"
    else:
        tip_source = "observed_insertion_end"
    top = bottom+length*axis
    mouths, fits = _openings(roles["cups"], by_id)
    if any(fit["radius_m"] <= 2.*radius+.012 for fit in fits):
        raise ValueError("Cup aperture is too narrow for tube radius uncertainty plus the original 12 mm alignment tolerance")
    depths = geometry.get("cup_inner_depths_m")
    if depths is not None and (not isinstance(depths, list) or len(depths) != len(mouths)):
        raise ValueError("cup_inner_depths_m must match the stable cup order")
    bases, measured_depths, floor_sources = [], [], []
    for index, cup in enumerate(roles['cups']):
        floor = _optional_point(by_id, cup.get('floor_keypoint_id'))
        if floor is not None:
            depth, source = float(mouths[index, 2]-floor[2]), 'observed_inner_floor'
        elif depths is not None and depths[index] is not None:
            depth, source = _positive(depths[index], 'cup inner depth', .5), 'previously_measured_inner_depth'
        else:
            depth, source = None, 'unknown'
        if depth is not None and not .022 < depth <= .5:
            raise ValueError('Cup inner depth must exceed the original 22 mm floor clearance')
        bases.append([float(mouths[index, 0]), float(mouths[index, 1]),
                      None if depth is None else float(mouths[index, 2]-depth)])
        measured_depths.append(depth)
        floor_sources.append(source)
    right = np.asarray(camera_right, dtype=float)
    if right.shape != (3,) or not np.isfinite(right).all() or np.linalg.norm(right[:2]) < 1e-8:
        raise ValueError("Insertion joystick mapping needs a finite horizontal camera-right axis")
    rotation = Rotation.from_quat(pose[3:])
    tube_ids = list(dict.fromkeys([tube["axis_from_keypoint_id"], tube["axis_toward_tip_keypoint_id"],
                                  tube["grasp_keypoint_id"], tube.get("tip_keypoint_id"), tube.get("top_keypoint_id")]))
    observed_tube = {str(key): rotation.inv().apply(by_id[key]-pose[:3]).tolist()
                     for key in tube_ids if type(key) is int and key in by_id and np.isfinite(by_id[key]).all()}
    local_ends = rotation.inv().apply(np.array([bottom, top])-pose[:3])
    sigma = _positive(geometry.get('keypoint_sigma_m', .002), 'keypoint_sigma_m', .02)
    return dict(controller=CONTROLLER, source_commit=SOURCE_COMMIT,
                stem_bottom=bottom.tolist(), stem_top=top.tolist(), tcp_pose=pose.tolist(),
                mouths=mouths.tolist(), bases=bases, camera_right_world=right.tolist(),
                tracked_ids=list(ids), roles=deepcopy(roles), tube_in_ee_m=observed_tube,
                tube_ends_in_ee_m=local_ends.tolist(), stem_bottom_in_ee_m=local_ends[0].tolist(),
                stem_top_in_ee_m=local_ends[1].tolist(), cups=deepcopy(roles['cups']), rim_fits=fits,
                tube_radius_m=radius, tube_length_m=length,
                cup_inner_depths_m=measured_depths, floor_sources=floor_sources,
                tip_source=tip_source, length_source=length_source,
                keypoint_sigma_m=sigma, uncertainty_source='configured_estimate_not_independent_accuracy_validation',
                point_semantics='Physical end surface reference; not an exact centerline. Radius bounds visible extent uncertainty.',
                insertion_target=dict(mode='observed_floor_required_before_descent', floor_clearance_m=.022,
                                      base_is_measured_floor=all(d is not None for d in measured_depths),
                                      anchor_is_exact_centerline=False),
                physical_contacts_measured=False, start_from_support=False, check_grasp=False,
                grasp_verification='operator_observation', grasp_release_automatic=False, requires_lb=False,
                geometry=geometry)


def _pose_error(measured, target):
    return (float(np.linalg.norm(measured[:3]-target[:3])),
            float((Rotation.from_quat(measured[3:])*Rotation.from_quat(target[3:]).inv()).magnitude()))


class InsertionControl:
    """Supply real-frame packets to RGBDTulipControl without a second control policy."""
    def __init__(self, scene, lower, upper, speed=DEFAULT_INSERTION_SPEED):
        if scene.get('controller') != CONTROLLER:
            raise ValueError('Insertion scene must identify the original planned RGB-D controller')
        if not np.isfinite(speed) or not 0. < speed <= .14:
            raise ValueError('Insertion cursor speed must be in (0, .14] m/s')
        self.scene = deepcopy(scene)
        self.roles = scene['roles']
        self.ids = list(scene['tracked_ids'])
        self.mouths = np.array(scene['mouths'], dtype=float)
        self.bases = np.array(scene['bases'], dtype=float)
        self.last_rim_fits = deepcopy(scene['rim_fits'])
        self.visual_warning = None
        self.last_packet = None
        self.last_frame = self.last_stamp = None
        self.static_floors = {}
        self.core = RGBDTulipControl(
            scene['tcp_pose'], scene['camera_right_world'],
            dict(bounds_min=list(lower), bounds_max=list(upper)),
            [cup['weight'] for cup in scene['cups']],
            held_color='tube_01', vase_ids=[cup['object_name'] for cup in scene['cups']],
            wait_for_reacquisition=True, manual_occlusion=True, stick_speed_mps=float(speed),
            start_from_support=False, check_grasp=False, yaw_offsets_deg=np.zeros(len(self.mouths)),
            require_observed_floor=True, allow_frame_gaps=True)
        self._load_observed_floor_cache(scene)
        # A floor directly observed in the handoff frame supersedes older
        # observations. A numeric inner-depth override is never an RGB-D cache.
        frame, captured_at = scene.get('frame_id'), scene.get('captured_at')
        if (type(frame) is int and frame >= 1 and type(captured_at) in (int, float)
                and np.isfinite(captured_at) and captured_at >= 0.):
            for index, cup in enumerate(scene['cups']):
                if scene['floor_sources'][index] == 'observed_inner_floor':
                    self.static_floors[cup['object_name']] = dict(
                        xyz=self.bases[index].copy(), frame=frame, rim=self.mouths[index].copy(),
                        captured_at=float(captured_at))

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
                    or not np.isfinite(rim).all() or not .022 < rim[2]-xyz[2] <= .5):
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
            if np.linalg.norm(self.mouths[slot]-rim) <= .005:
                self.static_floors[name] = dict(xyz=xyz.copy(), rim=rim.copy(), frame=frame,
                                                captured_at=float(stamp))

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

    def _packet(self, ids, points, frame, paired_pose):
        if list(ids) != self.ids:
            raise ValueError('Insertion tracking identities changed')
        by_id = _point_map(ids, points)
        stamp, now = float(frame['captured_at']), float(frame['control_time_s'])
        index, paired_stamp = frame['frame_id'], float(frame['paired_robot_received_at'])
        if type(index) is not int or index < 0 or not np.isfinite([stamp, now, paired_stamp]).all():
            raise ValueError('Insertion requires actual finite frame metadata')
        if not 0. <= now-stamp <= .25 or abs(paired_stamp-stamp) > .05:
            raise ValueError('Insertion RGB-D/EE observation is stale or not paired within 50 ms')
        paired_pose = _pose(paired_pose)
        tube = self.roles['tube']
        tip = _optional_point(by_id, tube.get('tip_keypoint_id'))
        top = _optional_point(by_id, tube.get('top_keypoint_id'))
        flower = dict(tip=self._site(tip), top=self._site(top),
                      lowest=self._site(None), visual_support=top is not None,
                      visible_extent_valid=False)
        if tip is not None and top is not None:
            axis = top-tip
            if np.linalg.norm(axis) < .04:
                raise ValueError('Visible physical tube endpoints collapsed')
            axis /= np.linalg.norm(axis)
            low = (tip if tip[2] <= top[2] else top).copy()
            low[2] -= 2.*self.scene['tube_radius_m']*np.linalg.norm(axis[:2])
            flower.update(lowest=self._site(low, source='rgbd_extent_estimate',
                                           sigma_z_m=self.scene['keypoint_sigma_m']),
                          visible_extent_valid=True)
        packet = dict(frame_valid=True, frame_index=index, frame_time_s=stamp,
                      control_time_s=now, flowers={'tube_01': flower}, vases={}, relative_depth={},
                      paired_robot_received_at=paired_stamp, paired_tcp_pose=paired_pose.tolist(),
                      uncertainty_source=self.scene['uncertainty_source'],
                      physical_contacts_measured=False, grasp_identity_verified=False)
        sigma = self.scene['keypoint_sigma_m']
        for slot, cup in enumerate(self.scene['cups']):
            name = cup['object_name']
            rim_points = [_optional_point(by_id, key) for key in cup['opening_keypoint_ids']]
            if any(point is None for point in rim_points):
                packet['vases'][name] = dict(rim=self._site(None), floor=self._site(None))
                continue
            rim = np.array(rim_points)
            fit = circle_from_rim(rim)
            center = np.array(fit['center_base_m'])
            if fit['radius_m'] <= 2.*self.scene['tube_radius_m']+.012:
                raise ValueError('Observed cup opening no longer supports tube clearance')
            self.mouths[slot] = center
            self.last_rim_fits[slot] = fit
            vase = dict(rim=self._site(center, fit_residual_m=fit['max_residual_m']),
                        front_rim=self._site(rim[0]), floor=self._site(None))
            floor = _optional_point(by_id, cup.get('floor_keypoint_id'))
            if floor is not None:
                if not .022 < center[2]-floor[2] <= .5:
                    raise ValueError('Observed cup floor contradicts its rim/depth geometry')
                vase['floor'] = self._site(floor, age_frames=0)
                self.static_floors[name] = dict(xyz=floor.copy(), frame=index, rim=center.copy(),
                                               captured_at=stamp)
            elif name in self.static_floors:
                prior = self.static_floors[name]
                # An unobserved floor is reusable only while its observed rim
                # agrees with the original fixture location; never translate it.
                if np.linalg.norm(center-prior['rim']) <= .005:
                    floor = prior['xyz'].copy()
                    vase['floor'] = self._site(floor, source='static_rgbd',
                                               observed_frame=prior['frame'],
                                               observed_captured_at=prior['captured_at'])
                else:
                    floor = None
            else:
                floor = None
            if floor is not None:
                self.bases[slot] = floor
            if tip is not None:
                depth = float(center[2]-tip[2])
                margin = 2.*(sigma+sigma)
                packet['relative_depth'][name] = dict(flower='tube_01', estimate_m=depth,
                    interval_m=[depth-margin, depth+margin], geometry_pair_valid=True)
                if floor is not None and vase['floor']['source'] in ('rgbd', 'static_rgbd'):
                    gap = float(tip[2]-floor[2])
                    vase['floor']['tip_gap'] = dict(flower='tube_01', estimate_m=gap,
                        interval_m=[gap-margin, gap+margin], geometry_pair_valid=True,
                        floor_source=vase['floor']['source'], rim_reobserved=True,
                        floor_observed_frame=self.static_floors[name]['frame'],
                        floor_observed_captured_at=self.static_floors[name]['captured_at'])
            packet['vases'][name] = vase
        return packet

    def _result(self, warning=None, consumed=False):
        reason = warning or self.core.hold_reason or self.core.reason
        tip = self.core.tip_command
        return dict(pose=self.pose, phase=self.core.phase, selected=self.selected,
                    confidence=self.beliefs, confidence_source='original_vlm_prior_and_projected_distance',
                    gripper=None, warning=reason, tip_command=None if tip is None else tip.copy(),
                    geometry_cached=self.core.guidance_source == 'manual_fk',
                    guidance_source=self.core.guidance_source,
                    controller_status=self.core.status, controller_result=self.core.result,
                    observation=self.last_packet, frame_consumed=consumed,
                    motion_clock_policy='bounded_control_period_per_new_observed_frame_no_catchup')

    def step(self, stick, dt, measured_pose, *, points=None, ids=None, frame_metadata=None, paired_pose=None):
        measured = _pose(measured_pose)
        stick = np.asarray(stick, dtype=float)
        if stick.shape != (2,) or not np.isfinite(stick).all() or not np.isfinite(dt) or not 0. < dt <= .1:
            raise ValueError('Insertion requires finite 2D input and a control period in (0, .1] s')
        distance, angle = _pose_error(measured, self.pose)
        if distance > .02 or angle > .12:
            raise ValueError(f'Robot has not followed insertion command: {distance*1000:.1f} mm, {angle:.3f} rad')
        if frame_metadata is None or points is None:
            return self._result('Waiting for a fresh observed RGB-D frame')
        index, stamp = frame_metadata.get('frame_id'), frame_metadata.get('captured_at')
        try:
            if type(index) is not int or not isinstance(stamp, (int, float)) or not np.isfinite(stamp):
                raise ValueError('Insertion requires actual finite frame metadata')
            if self.last_frame is not None and (index <= self.last_frame or stamp <= self.last_stamp):
                return self._result('Waiting for a new RGB-D frame; repeated frame does not advance control')
            packet = self._packet(ids, points, frame_metadata, paired_pose)
        except (ValueError, KeyError, TypeError) as exc:
            return self._result(str(exc))
        self.last_frame, self.last_stamp, self.last_packet = index, stamp, packet
        # Runtime's operator input and servo time remain bounded; time spent
        # waiting for visual inference is not accumulated into a motion jump.
        # _initialize/_refine_grasp derive object-to-wrist geometry inside the
        # original core. Use the measured wrist paired to these image points,
        # not a later servo sample; the outer following guard still uses the
        # latest measured wrist above.
        self.core.step(packet, _pose(paired_pose), stick, dt)
        return self._result(consumed=True)
