"""Pouring from a held vessel with the paper's law, without hardware."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.insertion import InsertionControl, TRANSIT_MARGIN_M, build_scene, check_openings, object_points
from cups.insertion_law import LOCALIZATION_M
from cups.kinematics import InvalidGrasp
from cups.pour_reach import MINIMUM_MARGIN_RAD, _follow, pour_margin
from cups.pouring_law import (MAX_TILT_RAD, OUTSIDE_TILT_RAD, PourLaw, SPOUT_RADIUS_M, TILT_SPEED, pour_scales)
from test_cups_insertion import LOWER, RIM, SPEED, opening
from test_cups_hand_turn import F_T_EE

HEIGHT, DT = .10, .02
FORWARD = np.array([.8, .6, 0.])


def vessel(spout=(.3, -.3, .1)):
    spout = np.array(spout)
    return dict(tip=spout, top=spout+[0., 0., .1], ahead=spout+.1*FORWARD, length_m=HEIGHT)


def control(cup_xy=((.5, 0.),), hand_turn=None, weights=None):
    held = vessel()
    hand = np.r_[held['tip']-.11*FORWARD-[0., 0., .02],
                 (Rotation.identity() if hand_turn is None else hand_turn).as_quat()]
    cups = [dict(object_name=f'cup_{i+1:02d}', mask_id=20+i, weight=1. if weights is None else weights[i])
            for i in range(len(cup_xy))]
    openings = {cup['object_name']: opening(xy) for cup, xy in zip(cups, cup_xy)}
    c = InsertionControl(build_scene(cups, openings, held, hand, [1., 0., 0.], hand[:3], [0., 1., 0.]),
                         LOWER, [.95, .7, .9], SPEED)
    pose = hand
    while True:
        result = c.step([0., 0.], DT, pose)
        pose = result['pose']
        if result['ready_finished']:
            return c, pose


def steer(c, pose, xy, *, until=lambda: False):
    """Push straight toward a point; return spout distance to the first cup, tilt and height per tick."""
    rows = []
    while (distance := np.linalg.norm(error := np.asarray(xy)-c.core.u)) > 2e-4 and not until():
        before = Rotation.from_quat(pose[3:])
        pose = c.step(c.core.table_mapping.T @ error/max(distance, SPEED*DT), DT, pose)['pose']
        spout, above, _ = c.held_endpoints(pose)
        up = (above-spout)/.1
        rows.append((np.linalg.norm(spout[:2]-c.mouths[0, :2]), np.arccos(np.clip(up[2], -1., 1.)), spout[2],
                     (Rotation.from_quat(pose[3:])*before.inv()).magnitude()/DT))
    return pose, np.array(rows)


@pytest.mark.parametrize('radius', [.030, .036, .045])
def test_scales_follow_table_2_and_equation_7(radius):
    action, centering = pour_scales(radius)
    assert action == radius
    starting = action*(-np.log(OUTSIDE_TILT_RAD/MAX_TILT_RAD))**.25
    assert starting*(1.-np.exp(-(starting/centering)**2))**2 <= radius-SPOUT_RADIUS_M-LOCALIZATION_M+1e-12


def test_a_cup_too_narrow_for_the_spout_is_named_before_grasping():
    with pytest.raises(ValueError, match='cup_01: .* spout'):
        check_openings(dict(cup_01=opening((.5, 0.), inner=.012)), vessel())


@pytest.mark.parametrize('turn', [None, Rotation.from_euler('xyz', [170., 20., 30.], degrees=True)])
def test_vessel_empties_over_the_cup_and_stands_up_again_when_steered_away(turn):
    c, pose = control(hand_turn=turn)
    start = c.core.u.copy()
    height = RIM+TRANSIT_MARGIN_M+HEIGHT
    assert c.held_endpoints(pose)[0][2] == pytest.approx(height, abs=1e-3) and c.phase == 'transit'
    pose, there = steer(c, pose, [.5, 0.])
    assert c.phase == 'pour' and there[-1, 0] < 1e-3 and there[-1, 1] == pytest.approx(MAX_TILT_RAD, abs=1e-3)
    # The spout goes down first, in the pouring direction.
    spout, above, _ = c.held_endpoints(pose)
    assert (above-spout) @ FORWARD > .099
    outside = there[:, 0] > opening((0., 0.))['radius_m']
    assert there[outside, 1].max() < OUTSIDE_TILT_RAD
    pose, back = steer(c, pose, start)
    assert back[-1, 1] < 1e-3 and c.phase == 'transit'
    both = np.vstack([there, back])
    np.testing.assert_allclose(both[:, 2], height, atol=1e-3)
    assert both[:, 3].max() < TILT_SPEED*1.05


def test_released_stick_holds_the_tilt():
    c, pose = control()
    pose, _ = steer(c, pose, [.5, 0.], until=lambda: c.core.commanded_tilt_rad > .5)
    for _ in range(20):
        result = c.step([0., 0.], DT, pose)
        np.testing.assert_array_equal(result['pose'], pose)
    assert 'Pouring into cup_01: tilted' in result['warning']


def test_the_stick_chooses_the_cup_and_no_switch_happens_while_pouring():
    c, pose = control(cup_xy=((.5, 0.), (.5, -.3)))
    pose, _ = steer(c, pose, [.5, -.3])
    assert c.selected == 1 and c.core.commanded_tilt_rad == pytest.approx(MAX_TILT_RAD, abs=1e-3)
    jumps, before = [], pose
    while c.selected == 1:
        error = np.array([.5, 0.])-c.core.u
        locked = c.core.locked
        pose = c.step(c.core.table_mapping.T @ error/np.linalg.norm(error), DT, before)['pose']
        jumps.append(np.linalg.norm(pose[:3]-before[:3]))
        before = pose
    assert not locked and max(jumps) < .003
    pose, rows = steer(c, pose, [.5, 0.])
    assert rows[-1, 0] < 1e-3 and rows[-1, 1] == pytest.approx(MAX_TILT_RAD, abs=1e-3)


def test_a_moved_cup_does_not_jump_the_command():
    c, pose = control()
    pose, _ = steer(c, pose, [.45, -.05])
    moved = [opening((.52, .03))]
    result = c.step([0., 0.], DT, pose, openings=moved)
    np.testing.assert_allclose(result['pose'], pose, atol=1e-12)


def reach(half_turn, mouth=(.364, -.261, .073)):
    """The moka pot of session pgr0yu3q, held from above and behind its handle."""
    spout, forward, hold = np.array([.1675, -.5785, .0797]), np.array([.799, .601, 0.]), np.array([.075, -.632, .065])
    approach = np.sin(np.deg2rad(30.))*forward-[0., 0., np.cos(np.deg2rad(30.))]
    jaw = np.cross([0., 0., 1.], forward)*(1. if half_turn else -1.)
    rotation = Rotation.from_matrix(np.column_stack((np.cross(jaw, approach), jaw, approach)))
    q = _follow(np.array([1.357, -.8229, -2.867, -1.5606, .2388, 2.0298, 1.5771 if half_turn else -1.5645]),
                hold, rotation, F_T_EE)
    return pour_margin(q, np.r_[hold, rotation.as_quat()], F_T_EE, spout, spout+.1*forward,
                       mouth[2]+TRANSIT_MARGIN_M+.1011, [mouth], [0., -.7, .02], [.85, .7, .9])


def test_the_half_turn_of_the_hand_decides_whether_the_vessel_can_be_emptied():
    assert reach(half_turn=False) > MINIMUM_MARGIN_RAD
    with pytest.raises(InvalidGrasp, match='tilting to .* joint 7'):
        reach(half_turn=True)


def test_a_cup_out_of_reach_is_reported_while_carrying():
    with pytest.raises(InvalidGrasp, match='carrying'):
        reach(half_turn=False, mouth=(.84, .65, .073))


def test_object_points_tell_a_vessel_from_a_tube():
    held = vessel()
    assert object_points(held).shape == (3, 3)
    del held['ahead']
    assert object_points(held).shape == (2, 3)
