"""Post-grasp shared control with RGB-D landmarks and wrist proprioception.

Vendored from master-thesis-workspace main@7f1d398d5dffbc2bec3932f290ef6993c5c8617e,
ReKepLab/ReKep/tulip_rgbd_control.py, the controller used by Planned-Tulip.
Original defaults retain the reference replay. Franka opts into named N targets,
no support stage, operator grasp judgement and observed-floor descent bounds.
"""

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .goal_belief import GoalBelief
    from .point_anchored_control import vector
    from .tulip_control import PLANNED_STICK_SPEED_MPS, _stem_rotation, alpha, beta
else:
    from goal_belief import GoalBelief
    from point_anchored_control import vector
    from tulip_control import PLANNED_STICK_SPEED_MPS, _stem_rotation, alpha, beta


VASES = ("teal", "orange")
CLEARANCE = .020
HALF_DEPTH = .067
FLOOR_GAP = .022
TOLERANCE = .005
MAX_FRAME_AGE = .25
MAX_UNOBSERVED_S = 2.
# Normal observed tracking during transfer peaks near 29 mm laterally. The
# wrist follows height much more closely, including at the vase opening.
FOLLOW_XY_M, FOLLOW_Z_M, FOLLOW_ANGLE = .035, .010, np.deg2rad(5.)


def _limited(delta, distance):
    length = np.linalg.norm(delta)
    return delta * min(1., distance / length) if length else delta


class Unobserved(ValueError):
    pass


class FinalDepthUnknown(Unobserved):
    pass


class Occluded(Unobserved):
    """Missing optical evidence that a human operator can bridge after entry."""


class GeometryConflict(Unobserved):
    """Positive evidence contradicts the last anchored grasp or fixture."""


def _point(entity, name):
    item = entity.get(name) or {}
    if item.get("source", "unknown") == "unknown":
        raise Unobserved(name + " unknown")
    try:
        xyz = vector(item["xyz"], (3,))
        sigma = float(item["sigma_m"])
    except (ValueError, KeyError, TypeError) as err:
        raise Unobserved(name + " invalid") from err
    if not np.isfinite(sigma) or sigma < 0. or sigma > .020:
        raise Unobserved(name + " uncertain")
    return xyz, sigma


def _sigma_z(entity, name, default):
    estimate = entity[name].get("sigma_z_m")
    if estimate is None:
        return default
    value = float(estimate)
    if not np.isfinite(value) or value < 0.:
        raise Unobserved(name + " invalid height uncertainty")
    return value


def _paired_interval(pkt, color, estimate, check_grasp=True):
    valid = (pkt["flowers"][color].get("co_motion_valid") if check_grasp
             else estimate.get("geometry_pair_valid") is True)
    if estimate.get("flower") != color or not valid:
        return None
    bounds = estimate.get("interval_m")
    if bounds is None:
        return None
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        return None
    center = float(estimate.get("estimate_m",bounds.mean()))
    if not bounds[0] <= center <= bounds[1]:
        return None
    return center,bounds


def _rim_relative(pkt, color, index, vase_ids=VASES, check_grasp=True):
    return _paired_interval(pkt, color, pkt.get("relative_depth", {}).get(vase_ids[index], {}), check_grasp)


def _floor_gap(pkt, color, index, vase_ids=VASES, check_grasp=True):
    floor = pkt["vases"][vase_ids[index]].get("floor", {})
    gap = floor.get("tip_gap") or {}
    fresh = floor.get("source") == "rgbd" and floor.get("age_frames",0) == 0
    anchored = (floor.get("source") == "static_rgbd" and gap.get("floor_source") == "static_rgbd"
                and gap.get("rim_reobserved") is True and gap.get("floor_observed_frame",0) >= 1)
    if floor.get("xyz") is None or not (fresh or anchored):
        return None
    return _paired_interval(pkt, color, gap, check_grasp)


def _settling_dz(tip, tcp, command):
    wrist_offset = Rotation.from_quat(tcp[3:]).inv().apply(tip-tcp[:3])
    return (command[:3]+Rotation.from_quat(command[3:]).apply(wrist_offset))[2]-tip[2]


def _at_half_command(depth, tip, tcp, command):
    estimated_after_settling = depth - _settling_dz(tip,tcp,command)
    # This starts the neutral interval. Physical certification below still
    # uses the complete measured interval and a continuous second of stillness.
    return depth >= HALF_DEPTH-TOLERANCE and estimated_after_settling >= HALF_DEPTH-.002


class RGBDTulipControl:
    """Only RGB-D estimates and the measured TCP cross the grasp handoff."""

    def __init__(self, previous_command, camera_right_world, workspace, vase_weights, only_pickup=False, *,
                 held_color, wait_for_reacquisition=False, manual_occlusion=False, stick_speed_mps=PLANNED_STICK_SPEED_MPS,
                 vase_ids=None, start_from_support=True, check_grasp=True, yaw_offsets_deg=None,
                 require_observed_floor=False, allow_frame_gaps=False, min_axis_length_m=.02,
                 paper_goal_belief=False, transit_margin_m=.085):
        if not isinstance(held_color, str) or not held_color:
            raise ValueError("Expected the selected held-object identity")
        self.held_color = held_color
        self.vase_ids = tuple(VASES if vase_ids is None else vase_ids)
        if (not self.vase_ids or any(not isinstance(name, str) or not name for name in self.vase_ids)
                or len(set(self.vase_ids)) != len(self.vase_ids)):
            raise ValueError("Expected distinct insertion-target identities")
        self.start_from_support = bool(start_from_support)
        self.check_grasp = bool(check_grasp)
        self.require_observed_floor = bool(require_observed_floor)
        self.allow_frame_gaps = bool(allow_frame_gaps)
        if not np.isfinite(min_axis_length_m) or min_axis_length_m <= 0.:
            raise ValueError("Expected a positive finite axis-length threshold")
        self.min_axis_length_m = float(min_axis_length_m)
        # Transit height z0 is the highest opening plus this margin. It must stay
        # above the clearance that releases a target after withdrawal.
        if not np.isfinite(transit_margin_m) or transit_margin_m <= CLEARANCE:
            raise ValueError("Transit margin must exceed the opening clearance")
        self.transit_margin_m = float(transit_margin_m)
        if only_pickup and not self.start_from_support:
            raise ValueError("Pickup-only mode requires the original support stage")
        if yaw_offsets_deg is None:
            yaw_offsets_deg = [25., -25.] if len(self.vase_ids) == 2 else np.zeros(len(self.vase_ids))
        self.yaw_offsets_deg = vector(yaw_offsets_deg, (len(self.vase_ids),))
        if not np.isfinite(stick_speed_mps) or stick_speed_mps <= 0.:
            raise ValueError("Expected a positive finite joystick speed")
        self.stick_speed_mps = stick_speed_mps
        self.only_pickup = only_pickup
        self.wait_for_reacquisition = wait_for_reacquisition
        self.manual_occlusion = manual_occlusion
        self.guidance_source = "visual"
        self.manual_guidance = {}
        self._manual_anchor = None
        self._manual_conflict = None
        self._reanchor_count = 0
        self._last_reanchor_frame = None
        self._last_reanchor_stamp = None
        self._workspace_z = (workspace["bounds_min"][2], workspace["bounds_max"][2]) if (
            len(workspace["bounds_min"]) >= 3 and len(workspace["bounds_max"]) >= 3) else (-np.inf, np.inf)
        self.pose = vector(previous_command, (7,))
        self.pose[3:] = Rotation.from_quat(self.pose[3:]).as_quat()
        right = vector(camera_right_world, (3,))[:2]
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("Camera right axis has no tabletop component")
        right /= np.linalg.norm(right)
        self.table_mapping = np.column_stack((right, [-right[1], right[0]]))
        self.bounds_min = vector(np.asarray(workspace["bounds_min"])[:2], (2,))
        self.bounds_max = vector(np.asarray(workspace["bounds_max"])[:2], (2,))
        if np.any(self.bounds_min >= self.bounds_max):
            raise ValueError("Empty cursor workspace")
        p = vector(np.ones(len(self.vase_ids)) if vase_weights is None else vase_weights, (len(self.vase_ids),))
        if np.any(p < 0.) or not np.any(p > 0.):
            raise ValueError("Invalid vase preferences")
        self.prior = self.confidence = p / p.sum()
        # Eq. (2) of the paper; the default keeps the vendored replay scoring.
        self.goal_belief = GoalBelief(self.prior) if paper_goal_belief else None
        self.phase, self.active = "rack_lift" if self.start_from_support else "transit", None
        self.result = self.reason = self.hold_reason = None
        self.status = "TRACKING"
        self.checkpoints = {}
        self.u = self._tip_in_tcp = self._upright = None
        self._entry_xy = self._entry_z = self._entry_radius = None
        self._entered = False
        self._inward = None
        self._exit_heading = None
        self._exit_travel = 0.
        self._last_frame = self._last_stamp = None
        self._unknown_time = 0.
        self._window = []
        self._window_kind = None
        self._jaws_at_grasp = None
        self._probe_start = None
        self._seen_tip = False
        self._top_reference = None
        self.grip_evidence = {}
        self._follow_time = 0.
        self._follow_best = None
        self._floor_progress = None
        self._depth_hold_reason = None

    @property
    def tip_command(self):
        if self._tip_in_tcp is None:
            return None
        return self.pose[:3] + Rotation.from_quat(self.pose[3:]).apply(self._tip_in_tcp)

    def _mark(self, key, pkt, **values):
        # Servo-only guidance has no new camera frame. Preserve the actual last
        # optical reference (or its absence) when recording an estimated phase.
        index, stamp = pkt["frame_index"], pkt["frame_time_s"]
        self.checkpoints.setdefault(key, dict(frame_index=int(index) if index is not None else None,
                                             frame_time_s=float(stamp) if stamp is not None else None,
                                             control_time_s=float(pkt["control_time_s"]), **values))

    def _hold(self, reason, dt, terminal=False):
        self._window.clear()
        self.hold_reason = reason
        self.status = "HOLD"
        self._unknown_time += dt
        if (terminal or not self.wait_for_reacquisition) and self._unknown_time >= MAX_UNOBSERVED_S - 1e-9:
            self.result = self.status = "INDETERMINATE"
            self.reason = reason

    def _following_error(self, pose, tcp, wrist):
        rotation = (Rotation.from_quat(pose[3:]) * wrist.inv()).magnitude()
        return max(np.linalg.norm(pose[:2]-tcp[:2])/FOLLOW_XY_M,
                   abs(pose[2]-tcp[2])/FOLLOW_Z_M, rotation/FOLLOW_ANGLE)

    def _wait_for_wrist(self, tcp, wrist, stick, dt):
        error = self._following_error(self.pose, tcp, wrist)
        # Even with a released joystick the last TCP command still drives the
        # actuators. Wait for encoder feedback before accepting a stable pose.
        if error < (1.-.0001 if np.any(stick) else .55):
            self._follow_time, self._follow_best = 0., None
            return False
        if self._follow_best is None or error < self._follow_best-.04:
            self._follow_time, self._follow_best = 0., error
        self._follow_time += dt
        self._window.clear()
        self.status, self.hold_reason = "HOLD", "腕部尚未跟上已发指令，等待实测位姿"
        if self._follow_time >= 2.-1e-8:
            self.result = self.status = "INDETERMINATE"
            self.reason = "腕部实测位姿持续未跟上指令"
        return True

    def _limit_command(self, previous, tcp, wrist):
        if self._following_error(self.pose, tcp, wrist) <= 1.:
            return
        xyz_delta = self.pose[:3]-previous[:3]
        start = Rotation.from_quat(previous[3:])
        turn = (Rotation.from_quat(self.pose[3:])*start.inv()).as_rotvec()
        lo, hi = 0., 1.
        for _ in range(18):
            fraction = (lo+hi)*.5
            q = (Rotation.from_rotvec(fraction*turn)*start).as_quat()
            candidate = np.r_[previous[:3]+fraction*xyz_delta, q]
            if self._following_error(candidate, tcp, wrist) <= 1.:
                lo = fraction
            else:
                hi = fraction
        self.pose = np.r_[previous[:3]+lo*xyz_delta, (Rotation.from_rotvec(lo*turn)*start).as_quat()]

    def _validate_frame(self, pkt):
        stamp = float(pkt["frame_time_s"])
        now = float(pkt["control_time_s"])
        idx = int(pkt["frame_index"])
        if (not pkt.get("frame_valid") or not np.isfinite([stamp, now]).all()
                or not -.000001 <= now-stamp <= MAX_FRAME_AGE):
            raise Occluded("RGB-D frame invalid or stale")
        if self._last_frame is not None and (idx <= self._last_frame or stamp <= self._last_stamp):
            raise Occluded("RGB-D frame repeated or out of order")
        self._last_frame, self._last_stamp = idx, stamp
        flower = pkt["flowers"][self.held_color]
        if not flower.get("visual_support"):
            residual = flower.get("co_motion_residual_m")
            if self.check_grasp and self.manual_occlusion and residual is not None and residual > .025 and flower.get("top", {}).get("source") == "rgbd":
                raise GeometryConflict("可见花头与腕部模板位置冲突")
            raise Occluded("held flower lacks current image support")
        return flower

    def _initialize(self, tip, top, tcp):
        axis = top-tip
        if (self.start_from_support and axis[2] <= 0.) or np.linalg.norm(axis) < self.min_axis_length_m:
            raise Unobserved("held stem axis unresolved")
        wrist = Rotation.from_quat(tcp[3:])
        axis /= np.linalg.norm(axis)
        key = _stem_rotation(axis, wrist)
        x = key.apply([1., 0., 0.])
        self._upright = Rotation.from_euler("z", np.arctan2(x[1], x[0])) * key.inv() * wrist
        self._tip_in_tcp = wrist.inv().apply(tip-tcp[:3])
        self._entry_z = self.pose[2]
        self.u = np.clip(tip[:2], self.bounds_min, self.bounds_max)
        self._entry_xy = self.u.copy()

    def _check_grip(self, flower, tcp, top, sphere_sigma):
        if not self.check_grasp:
            self.grip_evidence = dict(policy="operator_judgement", automatic_grasp_check=False)
            return
        if flower.get("co_motion_valid") is False:
            raise Unobserved("当前花头的视觉运动与夹爪运动不一致")
        wrist = Rotation.from_quat(tcp[3:])
        if flower["top"]["source"] != "rgbd":
            raise Unobserved("当前帧未直接观测到所持花的花头")
        local = wrist.inv().apply(top-tcp[:3])
        if self._top_reference is None:
            self._top_reference = (local, sphere_sigma)
        original, sd = self._top_reference
        observed = float(np.linalg.norm(local-original))
        bound = 2.*(sphere_sigma+sd)
        self.grip_evidence = dict(top_relative_displacement_m=observed, combined_uncertainty_m=bound)
        if observed-bound > .005:
            raise GeometryConflict("花头相对夹爪的位移超出观测误差，握持或花茎弯曲待确认")

    def _exit_intent(self, mouth, direction, strength, distance):
        offset = mouth[:2]-self.u
        radius = np.linalg.norm(offset)
        if radius > .004:
            away = direction @ offset / radius < -.30
        else:
            away = self._inward is not None and direction @ self._inward < .30
        if not self._entered or strength < .15 or not away:
            self._exit_heading, self._exit_travel = None, 0.
            return False, False
        if self._exit_heading is None or direction @ self._exit_heading < .75:
            self._exit_heading, self._exit_travel = direction.copy(), 0.
        self._exit_travel += distance
        return True, self._exit_travel >= .005

    def _refine_grasp(self, pkt, tcp, tip, distance):
        flower = pkt["flowers"][self.held_color]
        if flower["tip"]["source"] != "rgbd":
            return
        wrist = Rotation.from_quat(tcp[3:])
        local = wrist.inv().apply(tip-tcp[:3])
        # A first glimpse of a cut end often covers just a few pixels. Refine
        # the hand-to-tip transform only on fresh direct measurements, with
        # the same travel budget as the operator's stick.
        if pkt.get("attached_guidance"):
            # The adapter paired the image with the historical wrist. Reusing
            # the servo wrist for the same optical correction would move it twice.
            ends = np.asarray(pkt["tube_ends_in_wrist"])
            axis = ends[1]-ends[0]
        else:
            self._tip_in_tcp += _limited(.25*(local-self._tip_in_tcp), .45*distance)
            axis = wrist.inv().apply(np.asarray(flower["top"]["xyz"])-tip)
        axis /= np.linalg.norm(axis)
        nominal = self._upright.apply(axis)
        cross = np.cross(nominal, [0.,0.,1.])
        s = np.linalg.norm(cross)
        if s > 1e-8:
            tilt = np.arctan2(s, nominal[2]) * cross/s
            self._upright = Rotation.from_rotvec(_limited(.25*tilt, 2.*distance)) * self._upright

    def _choice(self, u, direction, mouths):
        if self.goal_belief is not None:
            p, _ = self.goal_belief.predict(self.u, u, mouths[:, :2])
        else:
            distance = np.linalg.norm(u + .075*direction - mouths[:, :2], axis=1)
            logits = np.log(.60*self.prior + .40/len(self.prior)) - distance / .026
            p = np.exp(logits - logits.max())
            p /= p.sum()
        best = int(p.argmax())
        if self.active is not None and (self._entered or p[best] <= p[self.active] + .10):
            best = self.active
        return best, p

    def _move_cursor(self, u, mouths):
        # Every accepted cursor motion after transport starts is steering evidence.
        if self.goal_belief is not None:
            self.confidence = self.goal_belief.update(self.u, u, mouths[:, :2])
        self.u = u

    def _direct_extent(self, flower):
        if all(flower[key]["source"] == "rgbd" for key in ("tip", "lowest")):
            return True
        return (not self.check_grasp and flower.get("visible_extent_valid") is True
                and all(flower[key]["source"] == "rgbd" for key in ("tip", "top"))
                and flower["lowest"]["source"] == "rgbd_extent_estimate")

    def _stable(self, kind, pkt, top, tip):
        if kind != self._window_kind:
            self._window.clear()
            self._window_kind = kind
        axis = top - tip
        if np.linalg.norm(axis) < 1e-8:
            raise Unobserved("held stem axis unresolved")
        now = float(pkt["frame_time_s"])
        if pkt.get("attached_guidance") and self._window and now-self._window[-1][0] > MAX_FRAME_AGE:
            self._window.clear()
        self._window.append((now, (top+tip)/2., axis/np.linalg.norm(axis)))
        while len(self._window) > 1 and now-self._window[1][0] >= 1. - 1e-8:
            self._window.pop(0)
        if now-self._window[0][0] < 1. - 1e-8:
            return False
        centers = np.array([s[1] for s in self._window])
        axes = np.array([s[2] for s in self._window])
        diameter = np.max(np.linalg.norm(centers[:,None] - centers[None,:], axis=-1))
        return diameter <= .005 and np.min(axes @ axes.T) >= np.cos(np.deg2rad(3.))

    def _operate(self, pkt, tcp, stick, dt, flower, top):
        try:
            tip, st = _point(flower, "tip")
            low, sl = _point(flower, "lowest")
            sl = _sigma_z(flower, "lowest", sl)
            if flower["tip"]["source"] == "rgbd":
                self._seen_tip = True
            if not self._seen_tip and not pkt.get("attached_guidance"):
                raise Unobserved("tip has never been observed outside the fixture")
        except Unobserved:
            if self.phase == "insert" and self._entered and np.any(stick):
                mouth, _ = _point(pkt["vases"][self.vase_ids[self.active]], "rim")
                delta = mouth[:2] - self.u
                radius = np.linalg.norm(delta)
                direction = self.table_mapping @ stick / np.linalg.norm(stick)
                strength = np.linalg.norm(stick)
                _, reversing = self._exit_intent(mouth, direction, strength, self.stick_speed_mps*dt*strength)
                if reversing:
                    self._mark(f"vase{self.active+1}_withdraw", pkt, tip_source="unknown")
                    self.phase, self._entry_z, self._entry_radius = "withdraw", self.pose[2], radius
            if self.phase not in ("rack_lift", "withdraw"):
                raise
            # Only vertical motion can expose an occluded grasped tip. Bound
            # both measured and requested travel, and limit servo following error.
            if self._probe_start is None:
                self._probe_start = (float(self.pose[2]), float(tcp[2]))
            z0, m0 = self._probe_start
            limit = .100 if self.phase == "rack_lift" else .20
            if max(self.pose[2]-z0, tcp[2]-m0) >= limit - 1e-8:
                raise Unobserved("tip not observed within vertical probe")
            self._window.clear()
            delta = self.stick_speed_mps*dt*np.linalg.norm(stick)
            self.pose[2] += max(0., min(delta, z0+limit-self.pose[2], tcp[2]+.008-self.pose[2]))
            return
        self._probe_start = None
        if self.u is None:
            self._initialize(tip, top, tcp)
        strength = np.linalg.norm(stick)
        distance = self.stick_speed_mps * dt * strength
        world = self.table_mapping @ stick
        direction = world / strength if strength else np.zeros(2)
        u = np.clip(self.u + self.stick_speed_mps * dt * world, self.bounds_min, self.bounds_max)
        kind = None
        if self.phase in ("rack_lift", "pickup_hold"):
            rack, sr = _point(pkt["rack"], "top")
            gap = low[2] - rack[2] - 2*(sl+_sigma_z(pkt["rack"], "top", sr))
            direct = self._direct_extent(flower)
            if self.phase == "pickup_hold":
                if gap < CLEARANCE:
                    raise Unobserved("pickup rack clearance unconfirmed")
                if not strength:
                    kind = "pickup_hold"
            elif strength and gap >= CLEARANCE and direct:
                self._mark("rack_clear", pkt, clearance_lower_m=float(gap), tip_source="rgbd", lowest_source="rgbd")
                self.phase = "pickup_hold" if self.only_pickup else "transit"
                self.u = u
            elif strength:
                if self.pose[2] - self._entry_z >= .25:
                    raise Unobserved("rack clearance unconfirmed at lift limit")
                self.pose[2] += min(distance, .25 + self._entry_z-self.pose[2])
                self.u = u
        else:
            rims = [_point(pkt["vases"][v], "rim") for v in self.vase_ids]
            mouths = np.array([r[0] for r in rims])
            if self.phase == "withdraw":
                idx = self.active
                sr = _sigma_z(pkt["vases"][self.vase_ids[idx]], "rim", rims[idx][1])
                gap = low[2] - mouths[idx, 2] - 2*(sl+sr)
                direct = self._direct_extent(flower)
                if strength:
                    old_r = np.linalg.norm(self.u-mouths[idx,:2])
                    r = np.linalg.norm(u-mouths[idx,:2])
                    attached = pkt.get("attached_guidance", False)
                    seen = direct and (not attached or pkt["vases"][self.vase_ids[idx]]["rim"]["source"] == "rgbd")
                    # With an occluded tip or cup, require outward intent and
                    # estimated clearance above every retained rim before switching.
                    estimated_gap = low[2] - max(mouths[:, 2]) - 2*(sl+max(r[1] for r in rims))
                    estimated_clear = attached and r >= old_r and estimated_gap >= CLEARANCE
                    if (gap >= CLEARANCE and seen) or estimated_clear:
                        if seen:
                            self._mark(f"vase{idx+1}_clear", pkt, clearance_lower_m=float(gap),
                                       tip_source="rgbd", lowest_source=flower["lowest"]["source"])
                        else:
                            self._mark(f"manual_vase{idx+1}_clear", pkt, estimated_clearance_m=float(estimated_gap),
                                       tip_source=flower["tip"]["source"], rim_source=pkt["vases"][self.vase_ids[idx]]["rim"]["source"])
                        self._entered = False
                        self.active, self.confidence = self._choice(u, direction, mouths)
                        self.phase = "transit"
                    elif r < old_r:
                        height = self._entry_z + max(0., r-self._entry_radius)
                        self.pose[2] -= min(distance, max(0., self.pose[2]-height))
                        if r <= self._entry_radius and self.pose[2] <= self._entry_z+.001:
                            self.phase, self._inward = "insert", direction.copy()
                    elif self.pose[2] >= self._entry_z+.25:
                        raise Unobserved("vase clearance unconfirmed at lift limit")
                    else:
                        self.pose[2] += min(distance, self._entry_z+.25-self.pose[2])
                    self._move_cursor(u, mouths)
            else:
                kind = self._vase_step(pkt, tcp, tip, st, low, sl, mouths, rims, u, direction, strength, distance)
        if kind and self._stable(kind, pkt, top, tip):
            evidence = {}
            if kind.endswith("_half"):
                paired = _rim_relative(pkt,self.held_color,self.active,self.vase_ids,self.check_grasp)
                if paired is not None:
                    evidence = dict(estimate_m=paired[0], interval_m=paired[1].tolist(),
                                    flower=self.held_color, vase=self.vase_ids[self.active])
            elif kind == "final":
                center, bounds = _floor_gap(pkt,self.held_color,self.active,self.vase_ids,self.check_grasp)
                floor = pkt["vases"][self.vase_ids[self.active]]["floor"]
                evidence = dict(estimate_m=center, interval_m=bounds.tolist(),
                                flower=self.held_color, vase=self.vase_ids[self.active],
                                floor_source=floor["tip_gap"].get("floor_source",floor["source"]),
                                floor_observed_frame=floor["tip_gap"].get("floor_observed_frame"))
                if pkt.get("semantic_role_verified") is False:
                    evidence["semantic_role_verified"] = False
            self._mark(kind, pkt, seconds=1., **evidence)
            if kind in ("final", "pickup_hold"):
                self.result = self.status = ("TARGET_REACHED" if kind == "final" and
                    pkt.get("semantic_role_verified") is False else "PASS")
        elif kind is None and (np.any(stick) or not pkt.get("intervening_servo_tick")):
            self._window.clear()

    def _vase_step(self, pkt, tcp, tip, st, low, sl, mouths, rims, u, direction, strength, distance):
        if self.active is None and not distance:
            return None
        idx, confidence = self._choice(u, direction, mouths) if distance else (self.active, self.confidence)
        mouth, sr = rims[idx]
        vase = pkt["vases"][self.vase_ids[idx]]
        stz = _sigma_z(pkt["flowers"][self.held_color], "tip", st)
        srz = _sigma_z(vase, "rim", sr)
        delta = mouth[:2] - self.u
        radius = np.linalg.norm(delta)
        center_error = np.linalg.norm(tip[:2]-mouth[:2])
        center_bound = center_error + 2*(st+sr)
        aligned = center_bound <= .012
        if not aligned and center_error <= .012:
            front, sf = _point(vase, "front_rim") if vase.get("front_rim",{}).get("xyz") is not None else (mouth, 0.)
            aperture_lower = np.linalg.norm(front[:2]-mouth[:2])-2*(sr+sf)
            aligned = center_bound <= aperture_lower
        gap_lower = low[2] - mouth[2] - 2*(sl+srz)
        if gap_lower < CLEARANCE and center_error < .030:
            self._entered = True
        candidate, reversing = self._exit_intent(mouth, direction, strength, distance)
        if candidate and not reversing:
            return None
        if reversing:
            self._mark(f"vase{idx+1}_withdraw", pkt, estimated_depth_m=float(mouth[2]-tip[2]))
            self.phase, self.active, self._entry_z = "withdraw", idx, self.pose[2]
            self._entry_radius = radius
            self.pose[2] += distance
            self._move_cursor(u, mouths)
            return None
        floor = None
        try:
            floor = _point(vase, "floor")
        except Unobserved:
            pass
        if not distance:
            self._floor_progress = None
            if pkt.get("attached_guidance") and self.vase_ids[idx] not in pkt["relative_depth"]:
                # A wrist prediction or cached rim can guide the operator, but
                # cannot supply a new sample to a half-depth or final dwell.
                return None
            if not aligned:
                return None
            estimate = _rim_relative(pkt,self.held_color,idx,self.vase_ids,self.check_grasp)
            center = mouth[2]-tip[2] if estimate is None else estimate[0]
            close_command = abs(mouth[2]-self.tip_command[2]-HALF_DEPTH) <= TOLERANCE
            if abs(center-HALF_DEPTH) <= TOLERANCE:
                if "relative_depth" in pkt and estimate is None:
                    raise Occluded("当前帧缺少所持花与目标瓶口的相对深度区间")
                half_ok = (abs(center-HALF_DEPTH)+2*(stz+srz) <= TOLERANCE if estimate is None else
                           estimate[1][0] >= HALF_DEPTH-TOLERANCE and estimate[1][1] <= HALF_DEPTH+TOLERANCE)
                if not half_ok:
                    raise Occluded("茎尖相对瓶口的深度不确定，无法确认半插")
                return f"vase{idx+1}_half"
            if close_command:
                if estimate is None:
                    raise Occluded("腕部已到半插附近，当前视觉深度超出允许范围")
                raise Unobserved("腕部已到半插附近，当前视觉深度超出允许范围")
            if floor is None:
                return None
            paired = _floor_gap(pkt,self.held_color,idx,self.vase_ids,self.check_grasp)
            gap = tip[2]-floor[0][2] if paired is None else paired[0]
            close_target = self.tip_command[2]-floor[0][2] <= FLOOR_GAP+TOLERANCE
            if gap <= FLOOR_GAP+TOLERANCE or close_target:
                if paired is None:
                    raise Occluded("当前帧没有所持花尖与可见瓶内底的配对间隙")
                if pkt.get("semantic_role_verified") is False:
                    # A model-labelled RGB-D point defines a nominal reference,
                    # not an independently certified physical inner floor. Keep
                    # its full uncertainty in the final evidence; reaching this
                    # reference is labelled TARGET_REACHED, never physical PASS.
                    if abs(gap-FLOOR_GAP) > TOLERANCE:
                        raise Occluded("功能关键点名义间隙尚未到达17至27毫米参考范围")
                elif paired[1][0] < FLOOR_GAP-TOLERANCE or paired[1][1] > FLOOR_GAP+TOLERANCE:
                    raise Occluded("当前花尖至瓶内底的间隙区间未完全落在17至27毫米内")
                return "final"
            return None
        inward = direction @ delta > 0.
        if inward and radius > .004 and strength >= .15:
            self._inward = direction.copy()
        if (inward and radius <= distance+1e-9) or (radius <= .004 and self._entered):
            u = mouth[:2].copy()
        r = np.linalg.norm(u-mouth[:2])
        high = mouths[:,2].max()+self.transit_margin_m
        fraction = alpha(r)
        if floor is None:
            # The operator's intermediate goal is referenced to the observed
            # rim. Beyond it the nominal floor-referenced task is undefined.
            target_z = high + fraction*(mouth[2]-HALF_DEPTH-high)
            if self.require_observed_floor:
                # Unknown depth only constrains vertical descent. The operator
                # must still be able to align over the opening or withdraw.
                if target_z < mouth[2]+.027:
                    self._depth_hold_reason = "Cup inner floor has not been observed; depth limited above the rim"
                target_z = max(target_z, mouth[2]+.027)
            else:
                relative = _rim_relative(pkt,self.held_color,idx,self.vase_ids,self.check_grasp)
                depth = mouth[2]-tip[2] if relative is None else relative[0]
                if radius <= .004 and _at_half_command(depth, tip, tcp, self.pose):
                    raise FinalDepthUnknown("瓶内底不可见，已到瓶口参考的半插深度，无法判定最终间隙")
                if radius <= .004 and abs(self.tip_command[2]-target_z)<.002 and depth < HALF_DEPTH-TOLERANCE:
                    raise Occluded("已到瓶口参考的半插目标附近，但视觉未确认预期深度")
        else:
            paired = _floor_gap(pkt,self.held_color,idx,self.vase_ids,self.check_grasp)
            bottom = floor[0][2] if paired is None else tip[2]-paired[0]
            target_z = high + fraction*(bottom+FLOOR_GAP-high)
            if r <= .004 and self.tip_command[2] <= bottom+FLOOR_GAP+.008:
                # The virtual cursor is at the mouth and the nominal tip is
                # already near its terminal height. Detect a stalled actual
                # approach without relying on equality of command and target.
                now = float(pkt["control_time_s"] if pkt.get("attached_guidance") else pkt["frame_time_s"])
                error = abs(tip[2]-bottom-FLOOR_GAP)
                state = self._floor_progress
                if state is None or state[0] != idx or error < state[2]-.0005:
                    self._floor_progress = (idx,now,error)
                elif now-state[1] >= 1.:
                    raise Unobserved("已到最终目标附近，持续推杆仍未确认所持花尖到内底的有效间隙")
            else:
                self._floor_progress = None
        if not aligned:
            target_z = max(target_z, mouth[2]+.027)
            if distance and center_error <= .012 and self.tip_command[2] <= target_z+.0005 and fraction > .7:
                if not pkt.get("attached_guidance"):
                    raise Unobserved("瓶口水平对中余量不足，暂停下插")
                # The wrist may already be at the descent limit while still
                # needing lateral steering to reach the alignment tolerance.
                self._depth_hold_reason = "瓶口水平对中余量不足，暂停下插"
        target_xy = mouth[:2] + beta(r)*(u-mouth[:2])
        self._refine_grasp(pkt, tcp, tip, distance)
        cur = self.tip_command
        desired = cur.copy()
        # Correct residual robot following error while a stick is pushed. This
        # term cannot independently integrate an offset or move a neutral wrist.
        feedback = _limited(.35*(cur-tip), .40*distance)
        desired[:2] += _limited(target_xy+feedback[:2]-cur[:2], 1.8*distance)
        corrected_z = target_z+feedback[2]
        if (self.require_observed_floor and floor is None) or (pkt.get("attached_guidance") and not aligned):
            corrected_z = max(corrected_z, mouth[2]+.027)
        desired[2] += np.clip(corrected_z-cur[2], -distance, distance)
        rot = Rotation.from_quat(self.pose[3:])
        upright = Rotation.from_euler("z", self.yaw_offsets_deg[idx], degrees=True) * self._upright
        rot = Rotation.from_rotvec(_limited((upright*rot.inv()).as_rotvec(), 8.*distance)) * rot
        self.pose = np.r_[desired - rot.apply(self._tip_in_tcp), rot.as_quat()]
        self.active, self.confidence = idx, confidence
        self._move_cursor(u, mouths)
        self.phase = "insert" if target_z < mouth[2]+.020 else "transit"
        return None

    def _manual_reference(self, pkt, flower, tcp, wrist):
        """Anchor the held contour and previously seen mouths after proven rack clearance."""
        if (not self.manual_occlusion or self.only_pickup
                or (self.start_from_support and "rack_clear" not in self.checkpoints)):
            return None
        if (self.check_grasp and not flower.get("co_motion_valid")) or not self._seen_tip:
            return None
        try:
            tip, st = _point(flower, "tip")
            low, sl = _point(flower, "lowest")
            rims = [_point(pkt["vases"][v], "rim") for v in self.vase_ids]
        except Unobserved:
            return None
        mouths = np.array([m for m, _ in rims])
        idx = self.active
        old = self._manual_anchor
        if old is None and self.phase != "transit" and (
                idx is None or self.phase != "insert" or not self._entered or tip[2] > mouths[idx,2]
                or np.linalg.norm(tip[:2]-mouths[idx,:2]) > .012):
            return None
        z_margin = 2*(_sigma_z(flower,"lowest",sl) + max(
            _sigma_z(pkt["vases"][v],"rim",rims[i][1]) for i,v in enumerate(self.vase_ids)))
        floors = [None]*len(self.vase_ids) if old is None else list(old["floors"])
        alignment = []
        for i,v in enumerate(self.vase_ids):
            vase = pkt["vases"][v]
            floor = vase.get("floor") or {}
            anchored = (floor.get("source") == "static_rgbd" and
                        _floor_gap(pkt,self.held_color,i,self.vase_ids,self.check_grasp) is not None)
            if floor.get("xyz") is not None and (floor.get("source") == "rgbd" or anchored):
                floors[i] = float(_point(vase,"floor")[0][2])
            # Use the same centering bound and observed aperture as _vase_step.
            sr = rims[i][1]
            limit = .012-2*(st+sr)
            if vase.get("front_rim",{}).get("xyz") is not None:
                front,sf = _point(vase,"front_rim")
                aperture = np.linalg.norm(front[:2]-mouths[i,:2])-2*(sr+sf)
                limit = max(limit, min(.012,aperture-2*(st+sr)))
            alignment.append(limit)
        if old is not None and (self.guidance_source == "manual_fk" or self._manual_conflict):
            expected = tcp[:3]+wrist.apply(old["tip"])
            if np.linalg.norm(tip-expected) > .010+2*st:
                raise GeometryConflict("重新观测到的花尖与手内估计位置冲突")
            if np.any(np.linalg.norm(mouths-old["mouths"],axis=1) > .015):
                raise GeometryConflict("重新观测到的瓶口与遮挡前的位置冲突")
            cleared = self.manual_guidance.get("cleared_vase")
            if self.phase == "transit" and cleared is not None and np.linalg.norm(tip[:2]-mouths[cleared,:2]) < .08:
                if low[2]-mouths[cleared,2]-z_margin < CLEARANCE:
                    raise GeometryConflict("重新观测到的花朵尚未退出原瓶")
        return dict(frame=int(pkt["frame_index"]), tip=wrist.inv().apply(tip-tcp[:3]),
                    low=wrist.inv().apply(low-tcp[:3]), mouths=mouths, floors=floors,
                    alignment=alignment,z_margin=float(z_margin))

    def _manual_step(self, pkt, tcp, wrist, stick, dt, reason):
        anchor = self._manual_anchor
        mouths = anchor["mouths"]
        idx = self.active if self.active is not None else int(np.argmax(self.prior))
        mouth = mouths[idx]
        tip = tcp[:3] + wrist.apply(anchor["tip"])
        low = tcp[:3] + wrist.apply(anchor["low"])
        depth = float(mouth[2]-tip[2])
        clearance = float(low[2]-mouth[2]-anchor["z_margin"])
        strength = np.linalg.norm(stick)
        distance = self.stick_speed_mps * dt * strength
        direction = self.table_mapping @ stick / strength if strength else np.zeros(2)
        u = np.clip(self.u + direction*distance, self.bounds_min, self.bounds_max)
        cmd_rot = Rotation.from_quat(self.pose[3:])
        commanded_tip = self.pose[:3] + cmd_rot.apply(anchor["tip"])
        fields = dict(source="manual_fk", last_visual_frame=anchor["frame"], phase=self.phase,
                      vase=self.vase_ids[idx] if self.active is not None else None, estimated_depth_m=depth, estimated_clearance_m=clearance,
                      tip_xyz=tip.tolist(), lowest_xyz=low.tolist(), reason=reason,
                      cleared_vase=self.manual_guidance.get("cleared_vase"))
        if self.guidance_source != "manual_fk":
            self._mark("manual_occlusion_start",pkt,**fields)
        self.guidance_source = "manual_fk"
        self.manual_guidance = fields
        self._window.clear()
        self._window_kind = None
        if not strength:
            return
        min_z,max_z = self._workspace_z
        aligned = np.linalg.norm(tip[:2]-mouth[:2]) <= anchor["alignment"][idx]
        if self.phase == "insert" and not aligned and (not self._entered or clearance >= CLEARANCE):
            self.phase = "transit"
        if self.phase == "insert":
            candidate, reversing = self._exit_intent(mouth,direction,strength,distance)
            if reversing:
                self.phase, self._entry_z = "withdraw", self.pose[2]
                self._entry_radius = np.linalg.norm(self.u-mouth[:2])
                self._mark(f"manual_vase{idx+1}_withdraw", pkt, **fields)
            elif not candidate:
                delta = mouth[:2]-self.u
                radius = np.linalg.norm(delta)
                heading = delta/radius if radius > .004 else self._inward
                if not aligned or heading is None or direction @ heading < .30:
                    fields["reason"] = "人工估计未确认瓶口对中或向内推杆，保持当前位姿"
                    return
                # Deeper travel is strictly proportional to held stick travel.
                # An observed inner floor bounds motion even during a camera blackout.
                floor = anchor["floors"][idx]
                if self.require_observed_floor and floor is None:
                    self._depth_hold_reason = "Cup inner floor has not been observed; depth limited above the rim"
                    stop = max(min_z, mouth[2]+.027)
                else:
                    stop = max(min_z, floor+FLOOR_GAP if floor is not None else -np.inf)
                self.pose[2] -= max(0., min(distance, commanded_tip[2]-stop, self.pose[2]-min_z))
                return
            else:
                return
        if self.phase == "withdraw":
            old_r, new_r = (np.linalg.norm(point-mouth[:2]) for point in (self.u,u))
            if new_r < old_r:
                self.pose[2] -= min(distance,max(0.,self.pose[2]-self._entry_z))
                if new_r <= self._entry_radius and self.pose[2] <= self._entry_z+.001:
                    self.phase, self._inward = "insert", direction.copy()
            elif low[2]-np.max(mouths[:,2])-anchor["z_margin"] >= CLEARANCE:
                # The clearance comes from measured wrist FK and the cached flower.
                # It must never populate the independent visual clear checkpoint.
                self._mark(f"manual_vase{idx+1}_clear", pkt, **fields)
                self.manual_guidance["cleared_vase"] = idx
                self._entered = False
                self.active,self.confidence = self._choice(u,direction,mouths)
                self.phase = "transit"
            else:
                self.pose[2] += max(0.,min(distance,max_z-self.pose[2]))
            self._move_cursor(u, mouths)
        elif self.phase == "transit":
            # At the start of transit the flower may still be lower than both
            # lips. Bring it to transport height with the same held stick.
            if low[2]-np.max(mouths[:,2])-anchor["z_margin"] < CLEARANCE:
                # If already centered over the active opening, stay axial. This
                # also preserves the original approach heading after a blackout.
                if self.active is not None and aligned and (
                        self._inward is not None and direction @ self._inward > .30):
                    self.phase, self._entered = "insert", True
                else:
                    self.pose[2] += max(0.,min(distance,max_z-self.pose[2]))
                self.manual_guidance["phase"] = self.phase
                return
            idx,self.confidence = self._choice(u,direction,mouths)
            self.active, mouth = idx,mouths[idx]
            delta = mouth[:2]-self.u
            radius = np.linalg.norm(delta)
            inward = direction @ delta > 0.
            if inward and radius > .004 and strength >= .15:
                self._inward = direction.copy()
            keep_center = radius <= .004 and self._inward is not None and direction @ self._inward >= .30
            if (inward and radius <= distance) or keep_center:
                u = mouth[:2].copy()
            r = np.linalg.norm(u-mouth[:2])
            target_xy = mouth[:2] + beta(r)*(u-mouth[:2])
            desired_tip = commanded_tip.copy()
            desired_tip[:2] += _limited(target_xy-commanded_tip[:2], 1.8*distance)
            upright = Rotation.from_euler("z",self.yaw_offsets_deg[idx],degrees=True)*self._upright
            turn = _limited((upright*cmd_rot.inv()).as_rotvec(), 8.*distance)
            rotation = Rotation.from_rotvec(turn)*cmd_rot
            self.pose = np.r_[desired_tip-rotation.apply(anchor["tip"]), rotation.as_quat()]
            self._move_cursor(u, mouths)
            if r <= .010 and np.linalg.norm(tip[:2]-mouth[:2]) <= anchor["alignment"][idx]:
                self._entered = True
                self.phase, self._inward = "insert", direction.copy()
        self.manual_guidance.update(phase=self.phase,vase=self.vase_ids[self.active],
                                    estimated_depth_m=float(mouths[self.active,2]-tip[2]),
                                    estimated_clearance_m=float(low[2]-mouths[self.active,2]-anchor["z_margin"]))

    def _reacquired(self, pkt, flower, ref, tcp, wrist, strength):
        def rejected():
            if self.allow_frame_gaps:
                self._reset_reanchor()
            return False
        if ref is None:
            return rejected()
        idx = self.active if self.active is not None else int(np.argmax(self.prior))
        vase = pkt["vases"][self.vase_ids[idx]]
        if vase["rim"].get("source") != "rgbd":
            return rejected()
        if self.phase == "insert" and "relative_depth" in pkt and (
                _rim_relative(pkt,self.held_color,idx,self.vase_ids,self.check_grasp) is None and _floor_gap(pkt,self.held_color,idx,self.vase_ids,self.check_grasp) is None):
            return rejected()
        direct = self._direct_extent(flower)
        registered = _rim_relative(pkt,self.held_color,idx,self.vase_ids,self.check_grasp) is not None
        # A registered moving body can guide transport without directly seeing
        # the cut end. Clearing a fixture still needs the ordinary direct proof.
        if not direct and not (self.phase in ("insert","transit") and registered):
            return rejected()
        frame = ref["frame"]
        stamp = float(pkt["frame_time_s"])
        if self.allow_frame_gaps:
            consecutive = (self._last_reanchor_frame is not None and frame > self._last_reanchor_frame
                           and self._last_reanchor_stamp is not None
                           and 0. < stamp-self._last_reanchor_stamp <= MAX_FRAME_AGE)
        else:
            consecutive = self._last_reanchor_frame == frame-1
        self._reanchor_count = self._reanchor_count+1 if consecutive else 1
        self._last_reanchor_frame = frame
        self._last_reanchor_stamp = stamp
        if self._reanchor_count < 3:
            return False
        self._manual_conflict = None
        # A visible lip cannot reinstate the autonomous half-depth target while
        # the human is steering deeper in a vase whose floor has never been seen.
        depth = ref["mouths"][idx,2] - (tcp[:3] + wrist.apply(ref["tip"]))[2]
        if (self.phase == "insert" and _floor_gap(pkt,self.held_color,idx,self.vase_ids,self.check_grasp) is None
                and depth >= HALF_DEPTH-TOLERANCE and (strength or depth > HALF_DEPTH+TOLERANCE)):
            self._manual_anchor = ref
            return False
        return True

    def invalidate_target_evidence(self):
        self._window.clear()
        self._floor_progress = None

    def step_attached(self, packet, tcp, stick, dt):
        """Run functional-keypoint guidance on measured servo ticks after a real grasp."""
        if self.start_from_support or self.check_grasp or not packet.get("attached_guidance"):
            raise ValueError("Attached guidance requires the real functional-keypoint adapter")
        flower = packet["flowers"][self.held_color]
        self.guidance_source = "visual" if flower["tip"]["source"] == "rgbd" else "manual_fk"
        if self.result is not None:
            return
        stick = _limited(np.clip(stick, -1., 1.), 1.)
        wrist = Rotation.from_quat(tcp[3:])
        if self._wait_for_wrist(tcp, wrist, stick, dt):
            return
        previous = self.pose.copy()
        self._depth_hold_reason = None
        ends = np.asarray(packet["tube_ends_in_wrist"])
        try:
            if self.u is None:
                tip, top = tcp[:3] + wrist.apply(ends)
                self._initialize(tip, top, tcp)
            self._tip_in_tcp = ends[0].copy()
            top, _ = _point(flower, "top")
            self._operate(packet, tcp, stick, dt, flower, top)
        except (ValueError, KeyError) as exc:
            self._hold(str(exc), dt)
            return
        self._limit_command(previous, tcp, wrist)
        self._unknown_time = 0.
        self.hold_reason = self._depth_hold_reason
        if self.result is None:
            self.status = ("DEPTH_LIMITED" if self._depth_hold_reason else
                           "MANUAL_GUIDANCE" if self.guidance_source == "manual_fk" else "TRACKING")

    def _reset_reanchor(self):
        self._reanchor_count = 0
        self._last_reanchor_frame = self._last_reanchor_stamp = None

    def step(self, packet, tcp_pose, stick, dt):
        if self.result is not None:
            return self.pose.copy()
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError("Control period must be positive")
        tcp = vector(tcp_pose, (7,))
        stick = _limited(np.clip(vector(stick, (2,)), -1., 1.), 1.)
        wrist = Rotation.from_quat(tcp[3:])
        if self._wait_for_wrist(tcp, wrist, stick, dt):
            return self.pose.copy()
        previous = self.pose.copy()
        self._depth_hold_reason = None
        try:
            if self.check_grasp:
                jaws = vector(packet["jaw_positions"], (2,))
                if self._jaws_at_grasp is None:
                    self._jaws_at_grasp = jaws
                elif np.sum(jaws-self._jaws_at_grasp) > .012:
                    self.result = self.status = "FAIL"
                    self.reason = "fingers opened after grasp handoff"
                    return self.pose.copy()
            try:
                flower = self._validate_frame(packet)
            except Occluded:
                if self.allow_frame_gaps:
                    self._reset_reanchor()
                raise
            top, ss = _point(flower,"top")
            self._check_grip(flower,tcp,top,ss)
            ref = self._manual_reference(packet,flower,tcp,wrist)
            if self.guidance_source == "manual_fk" or self._manual_conflict:
                if not self._reacquired(packet,flower,ref,tcp,wrist,np.any(stick)):
                    raise Occluded("等待当前花与瓶口的视觉重定位")
                self._mark("manual_reacquired",packet,source="visual",last_visual_frame=ref["frame"])
                self.guidance_source = "visual"
                self.manual_guidance = {}
            if ref is not None:
                self._manual_anchor = ref
            elif self._manual_anchor is not None:
                raise Occluded("缺少当前花尖、最低点或瓶口观测")
            self._operate(packet, tcp, stick, dt, flower, top)
            if self.manual_occlusion and self.phase == "transit" and self._manual_anchor is None:
                self._manual_anchor = self._manual_reference(packet,flower,tcp,wrist)
        except (Occluded, FinalDepthUnknown) as exc:
            if self.require_observed_floor and isinstance(exc, FinalDepthUnknown):
                self.hold_reason, self.status = str(exc), "DEPTH_LIMITED"
                self._unknown_time = 0.
                return self.pose.copy()
            if self._manual_anchor is None or self._manual_conflict:
                self._hold(self._manual_conflict or str(exc),dt,terminal=isinstance(exc,FinalDepthUnknown))
                return self.pose.copy()
            try:
                self._manual_step(packet,tcp,wrist,stick,dt,str(exc))
            except FinalDepthUnknown as depth_error:
                if self.require_observed_floor:
                    self.hold_reason, self.status = str(depth_error), "DEPTH_LIMITED"
                    self._unknown_time = 0.
                else:
                    self._hold(str(depth_error), dt, terminal=True)
                return self.pose.copy()
        except (ValueError, KeyError, TypeError) as exc:
            if self.allow_frame_gaps:
                self._reset_reanchor()
            if isinstance(exc, GeometryConflict) and self._manual_anchor is not None:
                self._manual_conflict = str(exc)
                self._reanchor_count, self._last_reanchor_frame = 0,None
            self._hold(str(exc), dt, terminal=isinstance(exc, FinalDepthUnknown))
            return self.pose.copy()
        self._limit_command(previous,tcp,wrist)
        self._unknown_time = 0.
        self.hold_reason = self._depth_hold_reason
        if self.result is None:
            self.status = ("DEPTH_LIMITED" if self._depth_hold_reason else
                           "MANUAL_GUIDANCE" if self.guidance_source == "manual_fk" else "TRACKING")
        return self.pose.copy()


class RGBDTulipReplay:
    """Generate ordinary joystick inputs using the same perception available to the operator."""

    def __init__(self, control, vase=None, switch_from=None):
        if not control.only_pickup and vase not in range(len(control.vase_ids)):
            raise ValueError("Choose a destination vase")
        if switch_from is not None and (switch_from not in range(len(control.vase_ids)) or switch_from == vase):
            raise ValueError("Choose distinct redirect vases")
        self.control, self.vase, self.switch_from = control, vase, switch_from
        self.stage, self.done = "rack_lift", False
        self._pause_start = self._first_wrist_z = None
        self._lift_paused = False
        self._holding_half = False

    def input(self, packet, tcp_pose, dt):
        ctl = self.control
        if ctl.result is not None:
            self.done, self.stage = True, "complete"
            return np.zeros(2)
        if ctl.phase == "pickup_hold":
            self.stage = "pickup_hold"
            return np.zeros(2)
        if self._first_wrist_z is None:
            self._first_wrist_z = float(tcp_pose[2])
        now = float(packet["frame_time_s"])
        if ctl.phase == "rack_lift" and not self._lift_paused and self.switch_from is not None:
            if self._pause_start is None and tcp_pose[2]-self._first_wrist_z >= .010:
                self._pause_start = now
            if self._pause_start is not None:
                if now-self._pause_start < 1.-1e-8:
                    self.stage = "pause_lift"
                    return np.zeros(2)
                self._lift_paused = True
        if ctl.only_pickup:
            self.stage = "rack_lift"
            return np.array([.55, 0.])
        redirected = self.switch_from is not None and f"vase{self.switch_from+1}_half" in ctl.checkpoints
        idx = self.switch_from if self.switch_from is not None and not redirected else self.vase
        self.stage = "approach_first" if self.switch_from is not None and not redirected else (
            "switch_second" if redirected else "direct_to_vase")
        try:
            slow_approach = False
            target = packet["vases"][ctl.vase_ids[idx]]
            mouth, _ = _point(target, "rim")
            # A paused joystick cannot move the plant. Settle at the requested
            # command and let the controller qualify the independent estimates.
            if ctl.active == idx and ctl.phase == "insert" and ctl.tip_command is not None:
                if self.switch_from is not None and not redirected:
                    relative = _rim_relative(packet,ctl.held_color,idx,ctl.vase_ids,ctl.check_grasp)
                    tip,_ = _point(packet["flowers"][ctl.held_color],"tip")
                    depth = mouth[2]-tip[2] if relative is None else relative[0]
                    if _at_half_command(depth, tip, tcp_pose, ctl.pose) or self._holding_half:
                        self._holding_half = True
                        self.stage = "pause_first"
                        return np.zeros(2)
                    if depth > HALF_DEPTH-.012:
                        # Approach the final few millimetres slowly to avoid
                        # crossing the entire acceptable interval in one step.
                        slow_approach = True
                    else:
                        slow_approach = False
                else:
                    floor = target.get("floor", {})
                    if floor.get("xyz") is not None:
                        tip,_ = _point(packet["flowers"][ctl.held_color],"tip")
                        z = _point(target,"floor")[0][2]
                        paired = _floor_gap(packet,ctl.held_color,idx,ctl.vase_ids,ctl.check_grasp)
                        gap = tip[2]-z if paired is None else paired[0]
                        settle_dz = _settling_dz(tip,tcp_pose,ctl.pose)
                        stop_gap = gap+settle_dz
                        certified_stop = (paired is not None and
                            paired[1][0]+min(0.,settle_dz) >= FLOOR_GAP-TOLERANCE and
                            paired[1][1]+max(0.,settle_dz) <= FLOOR_GAP+TOLERANCE)
                        if certified_stop or (gap <= FLOOR_GAP+TOLERANCE and stop_gap <= FLOOR_GAP+.002):
                            self.stage = "pause_final"
                            return np.zeros(2)
                        if gap <= FLOOR_GAP+.012:
                            slow_approach = True
            origin = ctl.u if ctl.u is not None else np.asarray(tcp_pose[:2])
            delta = mouth[:2] - origin
            dist = np.linalg.norm(delta)
            if dist <= .003 and ctl.active == idx and ctl._inward is not None:
                strength = .18 if slow_approach else .55
                return strength*(ctl.table_mapping.T @ ctl._inward)
            if dist < 1e-8:
                return np.zeros(2)
            return min(.55, dist/(ctl.stick_speed_mps*dt))*(ctl.table_mapping.T @ (delta/dist))
        except (KeyError, ValueError, TypeError):
            # A lift probe has no lateral DOF and can proceed with a visible
            # held body even while both vase estimates are unavailable.
            if ctl.phase == "rack_lift":
                return np.array([.55, 0.])
            return np.zeros(2)
