"""Original planned RGB-D controller regression and explicit Franka adapters."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ReKepLab.ReKep.tulip_rgbd_control import RGBDTulipControl, RGBDTulipReplay, _rim_relative, _floor_gap


def landmark(p, source="rgbd"):
    return dict(xyz=np.asarray(p).tolist(), sigma_m=.00025, source=source, pixels=64)


class OriginalFixture:
    def __init__(self, semantic_role_verified=None):
        self.mouths = np.array([[-.24, -.175, .84], [-.24, .175, .86]])
        self.floors = self.mouths-[[0., 0., .134], [0., 0., .154]]
        self.tcp = np.array([-.104, .006, .968, 0., 0., 0., 1.])
        self.local = np.array([-.016, -.006, -.19])
        self.idx = 0
        self.semantic_role_verified = semantic_role_verified
        self.control = RGBDTulipControl(self.tcp, [.3, .7, .1],
            dict(bounds_min=[-.6, -.5, .5], bounds_max=[0., .5, 1.5]), [.8, .2], held_color="red")
        self.replay = RGBDTulipReplay(self.control, vase=1, switch_from=0)

    def tick(self):
        tip = self.tcp[:3]+Rotation.from_quat(self.tcp[3:]).apply(self.local)
        flower = dict(tip=landmark(tip), lowest=landmark(tip), top=landmark(tip+[0, 0, .4]),
                      visual_support=True, co_motion_valid=True)
        vases = {}
        for name, mouth, floor in zip(("teal", "orange"), self.mouths, self.floors):
            gap = tip[2]-floor[2]
            pair = dict(flower="red", estimate_m=gap, interval_m=[gap-.001, gap+.001])
            vases[name] = dict(rim=landmark(mouth), floor=dict(landmark(floor), sigma_z_m=.004, tip_gap=pair))
        pkt = dict(flowers=dict(red=flower), vases=vases, rack=dict(top=landmark([0, 0, .812])),
                   frame_valid=True, jaw_positions=[.002, .002], frame_index=self.idx,
                   control_time_s=.05*self.idx, frame_time_s=.05*self.idx)
        if self.semantic_role_verified is not None:
            pkt["semantic_role_verified"] = self.semantic_role_verified
        command = self.control.step(pkt, self.tcp, self.replay.input(pkt, self.tcp, .05), .05)
        self.tcp[:3] += .35*(command[:3]-self.tcp[:3])
        current = Rotation.from_quat(self.tcp[3:])
        error = Rotation.from_quat(command[3:])*current.inv()
        self.tcp[3:] = (Rotation.from_rotvec(.35*error.as_rotvec())*current).as_quat()
        self.idx += 1
        return command


def test_original_planned_pickup_insert_redirect_trace_and_priors_unchanged():
    # Executed from immutable origin/main@7f1d398 tulip_rgbd_control.py. Includes
    # original support lift, measured partial follow, half insertion and redirect.
    expected = {
        37: ("transit", None, [-.104, .006, 1.031179454040527], [.8, .2]),
        38: ("transit", 0, [-.10811348973263522, .0007758903807240439, 1.0350294540405272],
             [.9999447624013781, 5.5237598621874916e-05]),
        70: ("insert", 0, [-.22890354960619388, -.16406758570597466, 1.0531459305916322],
             [.999999054269658, 9.45730342008541e-07]),
        121: ("withdraw", 0, [-.22803478497649732, -.1628002610879443, .9676387449608325],
              [.9999989728670754, 1.0271329247262192e-06]),
        150: ("transit", 1, [-.22766476731665533, -.14931451756928366, 1.0679183031425943],
              [.39208989261779953, .6079101073822005]),
        202: ("insert", 1, [-.22296337313522865, .17505897413878713, 1.073139751928421],
              [3.0275111256027036e-06, .9999969724888745]),
    }
    f = OriginalFixture()
    for i in range(270):
        pose = f.tick()
        if i in expected:
            phase, selected, xyz, confidence = expected[i]
            assert f.control.phase == phase and f.control.active == selected
            np.testing.assert_allclose(pose[:3], xyz, atol=1e-13)
            np.testing.assert_allclose(f.control.confidence, confidence, atol=1e-13)
    assert f.control.result == "PASS"
    assert sorted(f.control.checkpoints) == ["final", "rack_clear", "vase1_clear", "vase1_half", "vase1_withdraw"]


class HardwareFixture:
    def __init__(self, count=2, manual=True, strict_floor=True, allow_frame_gaps=False, min_axis_length_m=.02):
        self.names = [f"cup_{i+1:02d}" for i in range(count)]
        self.mouths = np.array([[.5, -.1+.2*i, .1] for i in range(count)])
        self.floors = self.mouths-[0, 0, .12]
        self.tcp = np.array([.3, 0., .3, 0., 0., 0., 1.])
        self.local = np.array([0., 0., -.1])
        self.idx = 0
        self.control = RGBDTulipControl(self.tcp, [1, 0, 0],
            dict(bounds_min=[0, -.7, .02], bounds_max=[.85, .7, .9]), np.arange(1, count+1),
            held_color="tube_01", vase_ids=self.names, start_from_support=False, check_grasp=False,
            yaw_offsets_deg=np.zeros(count), manual_occlusion=manual, wait_for_reacquisition=True,
            require_observed_floor=strict_floor, allow_frame_gaps=allow_frame_gaps,
            min_axis_length_m=min_axis_length_m)

    def packet(self):
        tip = self.tcp[:3]+Rotation.from_quat(self.tcp[3:]).apply(self.local)
        flower = dict(tip=landmark(tip), lowest=landmark(tip, "rgbd_extent_estimate"),
                      top=landmark(tip+[0, 0, .2]), visual_support=True, visible_extent_valid=True)
        vases, relative = {}, {}
        for name, mouth, floor in zip(self.names, self.mouths, self.floors):
            gap = tip[2]-floor[2]
            depth = mouth[2]-tip[2]
            pair = dict(flower="tube_01", estimate_m=gap, interval_m=[gap-.001, gap+.001], geometry_pair_valid=True)
            relative[name] = dict(flower="tube_01", estimate_m=depth, interval_m=[depth-.001, depth+.001], geometry_pair_valid=True)
            vases[name] = dict(rim=landmark(mouth), floor=dict(landmark(floor), tip_gap=pair))
        return dict(flowers=dict(tube_01=flower), vases=vases, relative_depth=relative,
                    frame_valid=True, frame_index=self.idx, frame_time_s=.05*self.idx, control_time_s=.05*self.idx)

    def tick(self, stick=(0, 0), change=None):
        packet = self.packet()
        if change:
            change(packet)
        self.tcp = self.control.step(packet, self.tcp, stick, .05)
        self.idx += 1
        return packet


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_generic_vlm_targets_no_support_or_grasp_evidence_required(count):
    f = HardwareFixture(count)
    before = f.tcp.copy()
    pkt = f.tick()
    assert "jaw_positions" not in pkt and "rack" not in pkt
    assert "co_motion_valid" not in pkt["flowers"]["tube_01"]
    assert f.control.phase == "transit" and f.control.status == "TRACKING"
    assert "rack_clear" not in f.control.checkpoints
    assert f.control.grip_evidence == dict(policy="operator_judgement", automatic_grasp_check=False)
    np.testing.assert_array_equal(f.tcp, before)
    assert f.control.prior.shape == (count,) and np.isclose(sum(f.control.prior), 1.)


def test_generic_roles_do_not_restore_empty_grasp_classification():
    f = HardwareFixture()
    for width in (.001, .08, .001):
        f.tick(change=lambda p: p.update(jaw_positions=[width, width]))
    assert f.control.result is None
    assert f.control._jaws_at_grasp is None
    assert not f.control.check_grasp


def test_geometric_pair_validates_identity_and_does_not_fake_co_motion():
    f = HardwareFixture()
    packet = f.packet()
    assert _rim_relative(packet, "tube_01", 0, f.names, False) is not None
    assert _floor_gap(packet, "tube_01", 0, f.names, False) is not None
    packet["relative_depth"][f.names[0]]["geometry_pair_valid"] = False
    assert _rim_relative(packet, "tube_01", 0, f.names, False) is None
    packet["vases"][f.names[0]]["floor"]["tip_gap"]["flower"] = "another_tube"
    assert _floor_gap(packet, "tube_01", 0, f.names, False) is None


def test_horizontal_tube_has_no_upright_rack_precondition():
    f = HardwareFixture()
    before = f.tcp.copy()
    f.tick(change=lambda p: p["flowers"]["tube_01"]["top"].update(xyz=[.5, 0., .2]))
    assert f.control.status == "TRACKING" and f.control._tip_in_tcp is not None
    local_axis = Rotation.from_quat(before[3:]).inv().apply([1., 0., 0.])
    np.testing.assert_allclose(f.control._upright.apply(local_axis), [0., 0., 1.], atol=1e-14)
    np.testing.assert_array_equal(f.tcp, before)


@pytest.mark.parametrize("minimum, initialized", [(.02, False), (1e-8, True)])
def test_functional_keypoint_axis_only_requires_nonzero_with_explicit_threshold(minimum, initialized):
    f = HardwareFixture(min_axis_length_m=minimum)
    packet = f.packet()
    tip = np.array(packet["flowers"]["tube_01"]["tip"]["xyz"])
    packet["flowers"]["tube_01"]["top"]["xyz"] = (tip+[0., 0., .005]).tolist()
    before = f.tcp.copy()
    f.control.step(packet, f.tcp, [0, 0], .05)
    assert (f.control._tip_in_tcp is not None) is initialized
    np.testing.assert_array_equal(f.control.pose, before)


def test_functional_keypoint_target_reached_is_not_physical_pass():
    f = OriginalFixture(semantic_role_verified=False)
    for _ in range(270):
        f.tick()
    assert f.control.result == f.control.status == "TARGET_REACHED"
    assert f.control.checkpoints["final"]["semantic_role_verified"] is False
    before = f.control.pose.copy()
    f.tick()
    np.testing.assert_array_equal(f.control.pose, before)


@pytest.mark.parametrize("functional", [False, True])
def test_default_two_mm_uncertainty_allows_only_nominal_functional_target_reached(functional):
    f = HardwareFixture(count=1, manual=False)
    f.tcp[:2] = f.mouths[0, :2]
    f.tcp[2] = f.floors[0, 2]+.022-f.local[2]
    f.control.pose = f.tcp.copy()

    def uncertain_points(packet):
        if functional:
            packet["semantic_role_verified"] = False
        for name in ("tip", "top", "lowest"):
            packet["flowers"]["tube_01"][name]["sigma_m"] = .002
        vase = packet["vases"][f.names[0]]
        for name in ("rim", "floor"):
            vase[name]["sigma_m"] = .002
        for estimate in (packet["relative_depth"][f.names[0]], vase["floor"]["tip_gap"]):
            gap = estimate["estimate_m"]
            estimate["interval_m"] = [gap-.008, gap+.008]

    f.tick(change=uncertain_points)
    f.control.active, f.control.phase, f.control._entered = 0, "insert", True
    for i in range(25):
        f.tick(change=uncertain_points)
        if i < 20:
            assert f.control.result is None  # original one-second stability window
    before = f.tcp.copy()
    if functional:
        assert f.control.result == f.control.status == "TARGET_REACHED"
        evidence = f.control.checkpoints["final"]
        assert evidence["semantic_role_verified"] is False
        np.testing.assert_allclose(evidence["interval_m"], [.014, .030], atol=1e-12)
        f.tick([1, 0], uncertain_points)
        np.testing.assert_array_equal(f.tcp, before)  # terminal command holds; no release action
    else:
        assert f.control.result is None and f.control.status == "HOLD"
        assert "间隙区间" in f.control.hold_reason
        assert "final" not in f.control.checkpoints


def test_repeat_frame_uses_explicit_occlusion_path_not_synthetic_frame_ids():
    f = HardwareFixture()
    packet = f.tick()
    before = f.tcp.copy()
    f.control.step(packet, f.tcp, [0, 0], .05)
    assert f.control._last_frame == packet["frame_index"]
    assert f.control.guidance_source == "manual_fk"
    np.testing.assert_array_equal(f.control.pose, before)


def test_cached_manual_geometry_uses_current_stick_without_fake_rack_clear():
    f = HardwareFixture()
    f.tick()
    assert f.control._manual_anchor is not None and "rack_clear" not in f.control.checkpoints
    before = f.tcp.copy()
    f.tick([.5, 0], lambda p: p.update(frame_valid=False))
    assert f.control.guidance_source == "manual_fk"
    assert not np.array_equal(before, f.tcp)
    assert "rack_clear" not in f.control.checkpoints


def test_extent_requires_visible_endpoints_and_explicit_measurement_validity():
    f = HardwareFixture()
    flower = f.packet()["flowers"]["tube_01"]
    assert f.control._direct_extent(flower)
    flower["visible_extent_valid"] = False
    assert not f.control._direct_extent(flower)
    flower["visible_extent_valid"] = True
    flower["tip"]["source"] = "observed_length"
    assert not f.control._direct_extent(flower)


@pytest.mark.parametrize("manual", [False, True])
def test_hardware_unknown_floor_never_uses_simulation_half_depth_fallback(manual):
    f = HardwareFixture(count=1, manual=manual)
    def unknown_floor(packet):
        packet["vases"][f.names[0]]["floor"] = dict(source="unknown")
    replay = RGBDTulipReplay(f.control, vase=0)
    limited_at = None
    for i in range(300):
        pkt = f.packet()
        unknown_floor(pkt)
        command = f.control.step(pkt, f.tcp, replay.input(pkt, f.tcp, .05), .05)
        f.tcp = command
        f.idx += 1
        assert f.control.tip_command[2] >= f.mouths[0, 2]+.027-1e-12
        if limited_at is None and f.control.hold_reason and "inner floor" in f.control.hold_reason:
            limited_at = (i, f.control.tip_command.copy())
    assert limited_at is not None and limited_at[0] < 250
    # The depth guard must allow completion of the sideways approach, and cannot
    # turn several seconds of inward stick into a terminal indeterminate state.
    assert np.linalg.norm(limited_at[1][:2]-f.mouths[0, :2]) > .001
    np.testing.assert_allclose(f.control.tip_command, f.mouths[0]+[0, 0, .027], atol=1e-9)
    assert f.control.result is None and f.control.status == "DEPTH_LIMITED"
    before = f.control.tip_command.copy()
    for _ in range(12):
        f.tick(-(f.control.table_mapping.T@f.control._inward), unknown_floor)
    assert f.control.result is None
    assert np.linalg.norm(f.control.tip_command[:2]-before[:2]) > .001


def test_hardware_unknown_floor_cannot_be_bypassed_by_occluded_manual_insert():
    f = HardwareFixture(count=1, manual=True)
    f.tcp[:2] = f.mouths[0, :2]
    f.control.pose = f.tcp.copy()
    f.tick(change=lambda p: p["vases"][f.names[0]].update(floor=dict(source="unknown")))
    f.control.active, f.control.phase = 0, "insert"
    f.control._entered = True
    f.control._inward = np.array([1., 0.])
    for _ in range(100):
        f.tick([1, 0], lambda p: p.update(frame_valid=False))
        assert f.control.tip_command[2] >= f.mouths[0, 2]+.027-1e-12
    np.testing.assert_allclose(f.control.tip_command, f.mouths[0]+[0, 0, .027], atol=1e-12)
    assert "inner floor" in f.control.hold_reason
    assert f.control.result is None
    for _ in range(12):
        f.tick([-1, 0], lambda p: p.update(frame_valid=False))
    assert f.control.result is None
    assert f.control.phase in ("withdraw", "transit")
    assert np.linalg.norm(f.control.tip_command[:2]-f.mouths[0, :2]) > .001


def test_unknown_floor_manual_occlusion_can_align_before_depth_limit():
    f = HardwareFixture(count=1)
    f.tick(change=lambda p: p["vases"][f.names[0]].update(floor=dict(source="unknown")))
    replay = RGBDTulipReplay(f.control, vase=0)
    for _ in range(150):
        packet = f.packet()
        packet["vases"][f.names[0]]["floor"] = dict(source="unknown")
        packet["frame_valid"] = False
        f.tcp = f.control.step(packet, f.tcp, replay.input(packet, f.tcp, .05), .05)
        f.idx += 1
        assert f.control.tip_command[2] >= f.mouths[0, 2]+.027-1e-12
    np.testing.assert_allclose(f.control.tip_command, f.mouths[0]+[0, 0, .027], atol=1e-6)
    assert f.control.guidance_source == "manual_fk" and f.control.result is None


def test_unknown_floor_feedback_cannot_push_command_below_rim_limit():
    f = HardwareFixture(count=1, manual=False)
    replay = RGBDTulipReplay(f.control, vase=0)
    for _ in range(300):
        packet = f.packet()
        packet["vases"][f.names[0]]["floor"] = dict(source="unknown")
        command = f.control.step(packet, f.tcp, replay.input(packet, f.tcp, .05), .05)
        # The measured arm trails the downward command; the original following
        # correction must not override the unknown-depth lower bound.
        f.tcp[:3] += .35*(command[:3]-f.tcp[:3])
        f.idx += 1
        assert f.control.tip_command[2] >= f.mouths[0, 2]+.027-1e-12
    assert f.control.result is None
    np.testing.assert_allclose(f.control.tip_command, f.mouths[0]+[0, 0, .027], atol=1e-6)


def test_unknown_floor_manual_occlusion_allows_neutral_hold_and_vertical_exit():
    f = HardwareFixture(count=1, manual=True)
    f.tcp[:2] = f.mouths[0, :2]
    f.tcp[2] = .16
    f.control.pose = f.tcp.copy()
    f.tick(change=lambda p: p["vases"][f.names[0]].update(floor=dict(source="unknown")))
    f.control.active, f.control.phase = 0, "insert"
    f.control._entered = True
    f.control._inward = np.array([1., 0.])
    before = f.tcp.copy()
    f.tick([0, 0], lambda p: p.update(frame_valid=False))
    np.testing.assert_array_equal(f.tcp, before)
    for _ in range(3):
        f.tick([-1, 0], lambda p: p.update(frame_valid=False))
    assert f.control.phase == "withdraw"
    assert f.tcp[2] > before[2]
    np.testing.assert_array_equal(f.tcp[[0, 1, 3, 4, 5, 6]], before[[0, 1, 3, 4, 5, 6]])


def reacquire_packet(f, frame, stamp):
    packet = f.packet()
    packet.update(frame_index=frame, frame_time_s=stamp, control_time_s=stamp)
    return packet


@pytest.mark.parametrize("allow_frame_gaps", [False, True])
def test_real_skipped_camera_frame_ids_reacquire_only_with_explicit_adapter(allow_frame_gaps):
    f = HardwareFixture(allow_frame_gaps=allow_frame_gaps)
    f.tick()
    f.tick(change=lambda p: p.update(frame_valid=False))
    assert f.control.guidance_source == "manual_fk"
    for frame, stamp in ((100, .2), (107, .3), (114, .4)):
        f.tcp = f.control.step(reacquire_packet(f, frame, stamp), f.tcp, [0, 0], .05)
    assert f.control._last_frame == 114  # no renumbering of the observed frames
    assert f.control.guidance_source == ("visual" if allow_frame_gaps else "manual_fk")
    if allow_frame_gaps:
        assert f.control.checkpoints["manual_reacquired"]["frame_index"] == 114


@pytest.mark.parametrize("invalid", ["frame", "tip", "long_gap", "out_of_order"])
def test_frame_gap_reacquisition_requires_three_uninterrupted_fresh_observations(invalid):
    f = HardwareFixture(allow_frame_gaps=True)
    f.tick()
    f.tick(change=lambda p: p.update(frame_valid=False))
    f.control.step(reacquire_packet(f, 100, .2), f.tcp, [0, 0], .05)
    assert f.control._reanchor_count == 1
    packet = reacquire_packet(f, 107, .3)
    next_stamp = .4
    if invalid == "frame":
        packet["frame_valid"] = False
    elif invalid == "tip":
        packet["flowers"]["tube_01"]["tip"] = dict(source="unknown")
    elif invalid == "long_gap":
        packet.update(frame_time_s=.6, control_time_s=.6)
        next_stamp = .7
    else:
        packet["frame_index"] = 99
    f.control.step(packet, f.tcp, [0, 0], .05)
    assert f.control.guidance_source == "manual_fk"
    # A valid observation after a long gap starts a new sequence itself.
    count = 2 if invalid == "long_gap" else 3
    for i in range(count):
        f.control.step(reacquire_packet(f, 114+7*i, next_stamp+.1*i), f.tcp, [0, 0], .05)
        assert f.control.guidance_source == ("visual" if i == count-1 else "manual_fk")


@pytest.mark.parametrize("verified", [False, True])
def test_manual_occlusion_retains_only_rim_verified_static_floor(verified):
    f = HardwareFixture(count=1)
    f.tick(change=lambda p: p["vases"][f.names[0]].update(floor=dict(source="unknown")))
    packet = f.packet()
    floor = packet["vases"][f.names[0]]["floor"]
    floor["source"] = "static_rgbd"
    floor["tip_gap"].update(floor_source="static_rgbd", rim_reobserved=verified, floor_observed_frame=1)
    f.control.step(packet, f.tcp, [0, 0], .05)
    cached = f.control._manual_anchor["floors"][0]
    assert cached == (f.floors[0, 2] if verified else None)
    f.idx += 1
    f.tick(change=lambda p: p.update(frame_valid=False))
    assert f.control.guidance_source == "manual_fk"
    assert f.control._manual_anchor["floors"][0] == cached


def test_invalid_vlm_target_identity_and_weight_count_rejected():
    base = dict(previous_command=[0, 0, .3, 0, 0, 0, 1], camera_right_world=[1, 0, 0],
                workspace=dict(bounds_min=[0, -.7, .02], bounds_max=[.85, .7, .9]), held_color="tube_01")
    for names, weights in (([], []), (["cup", "cup"], [1, 1]), (["cup"], [1, 1])):
        with pytest.raises(ValueError):
            RGBDTulipControl(**base, vase_ids=names, vase_weights=weights)
