"""Carrying and inserting a held tube with the paper's law, without hardware."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.insertion import InsertionControl, TRANSIT_MARGIN_M, build_scene, check_openings, seat_in_pads
from cups.insertion_law import FLOOR_GAP_M, LOCALIZATION_M, InsertionLaw, opening_scales
from ReKepLab.ReKep.goal_belief import GoalBelief
from ReKepLab.ReKep.tulip_control import LOCK_ALPHA

RIM, FLOOR, INNER, TUBE = .08, .005, .034, .008
LOWER, UPPER = [0., -.7, .02], [.85, .7, .9]
SPEED = .02
# Measured wrist (= fingertip frame) when the hand closed in session ie5ulf80.
IE5_CLOSURE = [0.2118598073720932, -0.6192244291305542, 0.08556671440601349, 0.8629562416895207, 0.1664452712028541, -0.47647232708455767, -0.0240128745870306]


def opening(xy, rim=RIM, floor=FLOOR, inner=INNER):
    return dict(center=np.array([*xy, rim]), radius_m=inner, outer_radius_m=inner+.004, floor_z=floor, area_m2=.008)


def held_scene(cup_xy=((.5, .1), (.5, -.15)), pose=(.4, 0., .2, 0., 0., 0., 1.), tilt_deg=0., length=.2, below=.12,
               weights=None):
    """A closed hand holding a tube ``below`` m above its tip; the hand's y axis is the closing axis."""
    pose = np.array(pose, dtype=float)
    turn = Rotation.from_euler('y', tilt_deg, degrees=True)
    tip, top = pose[:3]+turn.apply([[0., 0., -below], [0., 0., length-below]])
    cups = [dict(object_name=f'cup_{i+1:02d}', mask_id=20+i, weight=1./len(cup_xy) if weights is None else weights[i])
            for i in range(len(cup_xy))]
    openings = {cup['object_name']: opening(xy) for cup, xy in zip(cups, cup_xy)}
    tube = dict(tip=tip, top=top, length_m=length, radius_m=.007, tip_radius_m=TUBE)
    return build_scene(cups, openings, tube, pose, [1., 0., 0.], pose[:3], [0., 1., 0.])


def ready(scene=None, **kwargs):
    """A control past the automatic lift and turn, with a wrist that follows exactly."""
    control = InsertionControl(held_scene(**kwargs) if scene is None else scene, LOWER, UPPER, SPEED)
    pose = control.pose
    for _ in range(5000):
        result = control.step([0., 0.], .02, pose)
        pose = result['pose']
        if result['ready_finished']:
            return control, pose
    raise AssertionError('The automatic lift and turn did not finish')


def steer_to(control, pose, xy, *, tolerance=2e-4, limit=6000, stop=lambda result: False):
    """Push straight toward a point with the virtual cursor; return every result."""
    results = []
    for _ in range(limit):
        error = np.asarray(xy)-control.core.u
        distance = np.linalg.norm(error)
        if distance < tolerance:
            break
        stick = control.core.table_mapping.T @ error/max(distance, SPEED*.02)
        results.append(control.step(stick, .02, pose))
        pose = results[-1]['pose']
        if stop(results[-1]):
            break
    return results, pose


@pytest.mark.parametrize('inner, tube', [(.034, .0085), (.039, .0107), (.030, .0075), (.05, .008)])
def test_scales_follow_table_2_and_equation_7(inner, tube):
    transit, goal = RIM+TRANSIT_MARGIN_M, FLOOR+FLOOR_GAP_M
    action, centering = opening_scales(inner, tube, transit, RIM, goal)
    assert action == inner
    crossing = action*np.sqrt(-np.log((transit-RIM)/(transit-goal)))
    offset = crossing*(1.-np.exp(-(crossing/centering)**2))**2
    free = inner-tube-LOCALIZATION_M
    assert offset <= free+1e-12
    # Table II starts from the opening radius and widens only as far as needed.
    assert centering == pytest.approx(inner) or offset == pytest.approx(free)


@pytest.mark.parametrize('inner, tube, floor', [(.015, .008, FLOOR), (.034, .008, RIM)])
def test_a_cup_that_cannot_take_the_tube_is_named_before_grasping(inner, tube, floor):
    with pytest.raises(ValueError, match='cup_01'):
        check_openings(dict(cup_01=opening((.5, 0.), inner=inner, floor=floor)), dict(tip_radius_m=tube))


def test_tip_command_is_the_written_equation_after_the_blend():
    control, pose = ready(cup_xy=((.5, .1),))
    results, _ = steer_to(control, pose, [.5, .1])
    core, center = control.core, control.mouths[0]
    transit, goal = RIM+TRANSIT_MARGIN_M, FLOOR+FLOOR_GAP_M
    action, centering = opening_scales(INNER, TUBE, transit, RIM, goal)
    control, pose = ready(cup_xy=((.5, .1),))
    travelled = 0.
    for _ in range(len(results)):
        before = control.core.u.copy()
        stick = control.core.table_mapping.T @ (center[:2]-before)/np.linalg.norm(center[:2]-before)
        pose = control.step(stick, .02, pose)['pose']
        travelled += np.linalg.norm(control.core.u-before)
        if travelled < .02:  # The start blend over the last tracking error.
            continue
        r = np.linalg.norm(control.core.u-center[:2])
        beta = (1.-np.exp(-(r/centering)**2))**2
        alpha = np.exp(-(r/action)**2)
        expected = [*(center[:2]+beta*(control.core.u-center[:2])), transit-(transit-goal)*alpha]
        np.testing.assert_allclose(control.tip_command, expected, atol=1e-9)
        np.testing.assert_allclose(control.held_endpoints(pose)[0], control.tip_command, atol=1e-9)


@pytest.mark.parametrize('direction', np.radians(np.arange(0, 360, 45)))
def test_whole_insertion_and_withdrawal_stay_inside_the_opening(direction):
    """The tube must clear the wall by the localization allowance at every depth, both ways."""
    cup = np.array([.5, .1])
    control, pose = ready(cup_xy=(tuple(cup),), pose=(*(cup+.15*np.array([np.cos(direction), np.sin(direction)])), .2, 0., 0., 0., 1.))
    down, pose = steer_to(control, pose, cup)
    tip, top = control.held_endpoints(pose)
    np.testing.assert_allclose(tip, [*cup, FLOOR+FLOOR_GAP_M], atol=5e-4)
    assert down[-1]['phase'] == 'insert'
    up, pose = steer_to(control, pose, cup+[-.12, .05])
    assert up[-1]['phase'] == 'transit'
    assert control.held_endpoints(pose)[0, 2] == pytest.approx(RIM+TRANSIT_MARGIN_M, abs=1e-3)
    for result in down+up:
        tip, top = control.held_endpoints(result['pose'])
        axis = (top-tip)/np.linalg.norm(top-tip)
        assert axis[2] > np.cos(np.radians(.6))
        if tip[2] < RIM:
            # The wall limits the whole part of the tube below the rim.
            crossing = tip+axis*(RIM-tip[2])/axis[2]
            for point in (tip, crossing):
                assert np.linalg.norm(point[:2]-cup) <= INNER-TUBE-LOCALIZATION_M+5e-4


def test_release_holds_and_the_reverse_push_retraces_the_descent():
    control, pose = ready(cup_xy=((.5, .1),))
    down, pose = steer_to(control, pose, [.51, .1])
    start = control.core.u.copy()
    for _ in range(20):
        held = control.step([0., 0.], .02, pose)
        np.testing.assert_array_equal(held['pose'], pose)
    heights = []
    for _ in range(100):
        pose = control.step([-1., 0.], .02, pose)['pose']
        heights.append((control.core.u.copy(), pose.copy()))
    for u, expected in heights[::-1][1:]:
        pose = control.step([1., 0.], .02, pose)['pose']
        np.testing.assert_allclose(control.core.u, u, atol=1e-12)
        np.testing.assert_allclose(pose, expected, atol=1e-9)
    assert np.linalg.norm(start-heights[0][0]) == pytest.approx(SPEED*.02)


def test_target_switches_only_after_withdrawing_and_without_a_jump():
    control, pose = ready()
    down, pose = steer_to(control, pose, [.5, .1])
    assert control.selected == 0 and control.phase == 'insert'
    across, pose = steer_to(control, pose, [.5, -.15])
    assert control.selected == 1 and across[-1]['phase'] == 'insert'
    previous = down[-1]
    for result in across:
        if result['selected'] != previous['selected']:
            assert previous['phase'] == 'transit'  # Eq. (2) may not switch while inserted.
        step = np.linalg.norm(result['pose'][:3]-previous['pose'][:3])
        assert step < 6.*SPEED*.02
        previous = result
    np.testing.assert_allclose(control.held_endpoints(pose)[0], [.5, -.15, FLOOR+FLOOR_GAP_M], atol=5e-4)


def test_belief_is_equation_2_and_holds_on_release():
    control, pose = ready(weights=[.7, .3])
    reference = GoalBelief([.7, .3])
    np.testing.assert_allclose(control.beliefs, reference.belief)
    aim = control.mouths[1, :2]-control.core.u
    stick = control.core.table_mapping.T @ (aim/np.linalg.norm(aim))
    for _ in range(200):
        before = control.core.u.copy()
        pose = control.step(stick, .02, pose)['pose']
        reference.update(before, control.core.u, control.mouths[:, :2])
        np.testing.assert_allclose(control.beliefs, reference.belief, atol=1e-13)
    assert control.selected == 1
    held = control.beliefs
    for _ in range(20):
        control.step([0., 0.], .02, pose)
    np.testing.assert_array_equal(control.beliefs, held)


@pytest.mark.parametrize('count', [1, 2, 3])
def test_any_number_of_cups_can_be_reached(count):
    cups = tuple((.5, -.2+.2*i) for i in range(count))
    for xy in cups:
        control, pose = ready(cup_xy=cups)
        _, pose = steer_to(control, pose, xy)
        np.testing.assert_allclose(control.held_endpoints(pose)[0], [*xy, FLOOR+FLOOR_GAP_M], atol=5e-4)


def test_moved_cup_is_followed_without_a_jump_but_not_while_inserted():
    control, pose = ready(cup_xy=((.5, .1),))
    first = control.openings
    _, pose = steer_to(control, pose, [.45, .05])
    moved = [dict(first[0], center=np.array([.52, .13, RIM]))]
    result = control.step([0., 0.], .02, pose, openings=moved)
    np.testing.assert_array_equal(result['pose'], pose)
    _, pose = steer_to(control, pose, [.52, .13])
    np.testing.assert_allclose(control.held_endpoints(pose)[0], [.52, .13, FLOOR+FLOOR_GAP_M], atol=5e-4)
    again = [dict(moved[0], center=np.array([.56, .13, RIM]))]
    for _ in range(3):
        control.step([0., 0.], .02, pose, openings=again)
    np.testing.assert_allclose(control.mouths[0], moved[0]['center'])


def test_command_waits_for_a_slow_arm_and_stops_if_it_is_lost():
    control, pose = ready(cup_xy=((.5, .1),))
    for _ in range(200):
        result = control.step([1., 0.], .02, pose)
    assert 'catch up' in result['warning']
    assert np.linalg.norm(result['pose'][:3]-pose[:3]) < .013
    lost = pose.copy()
    lost[1] += .03
    with pytest.raises(ValueError, match='not followed'):
        control.step([0., 0.], .02, lost)


def test_command_stops_at_the_workspace_and_can_steer_back():
    # The hand sits 5 cm outside the tip, so it reaches the limit before the cursor.
    scene = held_scene(cup_xy=((.5, .1),), pose=(.75, 0., .2, 0., 0., 0., 1.))
    scene['tube']['ends_in_ee_m'] = (np.array(scene['tube']['ends_in_ee_m'])-[.05, 0., 0.]).tolist()
    control, pose = ready(scene)
    for _ in range(600):
        result = control.step([1., 0.], .02, pose)
        pose = result['pose']
        assert np.all(pose[:3] <= UPPER)
    assert 'Workspace limit' in result['warning']
    back = control.step([-1., 0.], .02, pose)
    assert back['pose'][0] < pose[0]


def test_whole_views_refine_the_grip_and_cut_off_or_turned_ones_do_not():
    control = InsertionControl(held_scene(), LOWER, UPPER, SPEED)
    wrist = control.pose
    start = control.local_ends.copy()
    tip, top = control.held_endpoints(wrist)
    # 4 degrees within the pad plane; the 3 mm along the closing axis is impossible.
    turn = Rotation.from_euler('y', 4., degrees=True)
    seen = [dict(tip=wrist[:3]+turn.apply(tip-wrist[:3])+[0., .003, 0.],
                 top=wrist[:3]+turn.apply(top-wrist[:3])+[0., .003, 0.])]
    hidden_end = dict(tip=tip+[0., 0., .03], top=top)
    wrong = Rotation.from_euler('y', 30., degrees=True)
    turned = dict(tip=wrist[:3]+wrong.apply(tip-wrist[:3]), top=wrist[:3]+wrong.apply(top-wrist[:3]))
    assert not control.see_tube(hidden_end, wrist) and not control.see_tube(turned, wrist)
    np.testing.assert_array_equal(control.local_ends, start)
    # The arm moved between capture and now; the capture pose counts.
    for i in range(5):
        shift = np.array([0., 0., .01*i])
        capture = wrist.copy()
        capture[:3] += shift
        assert control.see_tube({key: value+shift for key, value in seen[0].items()}, capture)
    expected = turn.apply(start)
    np.testing.assert_allclose(control.local_ends, expected, atol=2e-6)


def test_grip_is_recorded_once_when_steering_starts():
    control, pose = ready()
    local = control.local_ends.copy()
    tip, top = control.held_endpoints(pose)
    for _ in range(10):
        assert not control.see_tube(dict(tip=tip+[.004, 0., 0.], top=top), pose)
    np.testing.assert_array_equal(control.local_ends, local)


def test_law_reuses_the_simulation_core_without_overriding_its_step():
    for name in ('step', '_advance_blend', '_start_blend', 'locked'):
        assert name not in vars(InsertionLaw)
    control, _ = ready()
    assert control.core.alpha < LOCK_ALPHA and not control.core.locked


def test_closed_pads_reproduce_the_tube_turn_seen_in_session_ie5ulf80():
    pose = np.array(IE5_CLOSURE)
    wrist = Rotation.from_quat(pose[3:])
    ends = np.array([[.3902999758720398, -.5787250995635986, -.0018752515316009521],
                     [.04283100366592407, -.6365042924880981, .16440236568450928]])
    seated = seat_in_pads(ends, *ends, pose[:3], wrist.apply([0., 1., 0.]))
    # Attachment measured by the camera while the closed hand carried the tube.
    seen = np.array([[.1868622411939394, -.017065307352433418, -.11160610438411014],
                     [-.1596374788047054, .007201795402292391, .11381228858057073]])

    def error(world):
        a, b = (np.diff(x, axis=0)[0] for x in (wrist.inv().apply(world-pose[:3]), seen))
        return np.degrees(np.arccos(a @ b/np.linalg.norm(a)/np.linalg.norm(b)))
    assert error(ends) == pytest.approx(13.8, abs=.1)
    assert error(seated) == pytest.approx(3.4, abs=.1)


@pytest.mark.parametrize('tilt', [0., 10., 40.])
def test_pads_change_only_the_direction_and_offset_along_the_jaw(tilt):
    turn = Rotation.from_euler('xz', [tilt, 25.], degrees=True)
    jaw, pads = turn.apply([0., 1., 0.]), np.array([.3, 0., .2])
    ends = np.array([[.31, .01, .02], [.31, .01, .30]])
    seated = seat_in_pads(ends, *ends, pads, jaw)
    np.testing.assert_allclose((seated-pads) @ jaw, 0., atol=1e-12)
    assert np.linalg.norm(seated[1]-seated[0]) == pytest.approx(.28)
    # Already flat and centered: closing again changes nothing.
    np.testing.assert_allclose(seat_in_pads(seated, *seated, pads, jaw), seated, atol=1e-12)


def test_tube_held_end_on_keeps_its_observed_direction():
    ends = np.array([[.3, -.1, .2], [.3, .1, .2]])
    np.testing.assert_array_equal(seat_in_pads(ends, *ends, np.array([.3, 0., .2]), [0., 1., 0.]), ends)
