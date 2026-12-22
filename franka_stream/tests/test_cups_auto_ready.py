"""Automatic lift and upright turn between closing the hand and steering."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.insertion import InsertionControl, READY_LIFT_SPEED, READY_TURN_SPEED, TRANSIT_MARGIN_M, build_scene
from test_cups_insertion import observations

RIM = .08


def held(tilt_deg, about='y', upper_z=.9):
    roles, ids, points, pose = observations(2)
    turn = Rotation.from_euler(about, tilt_deg, degrees=True)
    points[:5] = pose[:3]+turn.apply(points[:5]-pose[:3])
    points[:5, 2] += .03-min(points[3, 2], points[4, 2])
    pose[2] = points[0, 2]
    scene = build_scene(roles, ids, points, pose, [1., 0., 0.], {})
    scene.update(frame_id=30, captured_at=10.)
    return InsertionControl(scene, [0., -.7, .02], [.85, .7, upper_z], .01, auto_ready=True), pose


def follow(measured, target, gain):
    out = measured+gain*(target-measured)
    start = Rotation.from_quat(measured[3:])
    out[3:] = (Rotation.from_rotvec(gain*(Rotation.from_quat(target[3:])*start.inv()).as_rotvec())*start).as_quat()
    return out


@pytest.mark.parametrize('gain', [1., .08])
@pytest.mark.parametrize('about', ['y'])
@pytest.mark.parametrize('tilt', [25., 90.])
def test_lifts_vertically_then_turns_in_place_and_hands_over_at_transit_height(tilt, about, gain):
    c, start = held(tilt, about)
    measured, previous, now, stages, turning_xyz = start.copy(), start.copy(), 11., [], None
    ends = c.held_endpoints(measured)
    lowest_at_turn = np.inf
    for _ in range(6000):
        now += .02
        # A pushed stick must not steer the automatic part.
        r = c.step([1., .5], .02, measured, now=now)
        pose = r['pose']
        assert np.linalg.norm(pose[:3]-previous[:3]) <= READY_LIFT_SPEED*.02+1e-12
        assert (Rotation.from_quat(pose[3:])*Rotation.from_quat(previous[3:]).inv()).magnitude() <= READY_TURN_SPEED*.02+1e-9
        np.testing.assert_allclose(pose[:2], start[:2], atol=1e-12)
        if not stages or stages[-1] != r['phase']:
            stages.append(r['phase'])
        if r['phase'] == 'lift':
            np.testing.assert_allclose(pose[3:], start[3:], atol=1e-12)
        else:
            lowest_at_turn = min(lowest_at_turn, c.held_endpoints(pose)[:, 2].min())
        previous = pose
        measured = follow(measured, pose, gain)
        if r['ready_finished']:
            break
    assert r['ready_finished'] and stages[0] == 'lift' and stages[-1] == 'transit'
    tip, top = c.held_endpoints(c.pose)
    axis = (top-tip)/np.linalg.norm(top-tip)
    assert axis[2] > np.cos(np.deg2rad(.6))
    assert tip[2] == pytest.approx(RIM+TRANSIT_MARGIN_M, abs=.002)
    if tilt <= 90.:
        assert lowest_at_turn > RIM+TRANSIT_MARGIN_M-.002
    # The steering cursor starts at the upright tip and nothing jumps.
    first = c.step([0., 0.], .02, measured, now=now+.02)
    np.testing.assert_allclose(first['pose'], c.pose, atol=1e-12)
    np.testing.assert_allclose(c.core.u, c.held_endpoints(measured)[0, :2], atol=1e-9)
    assert np.linalg.norm(first['pose'][:3]-previous[:3]) < 1e-9


def test_unfollowed_command_waits_instead_of_running_away():
    c, start = held(25.)
    for i in range(500):
        c.step([0., 0.], .02, start, now=11.+.02*i)
    assert c.pose[2]-start[2] < .009 and c.ready_stage == 'lift'


def test_transit_height_outside_workspace_holds_without_moving():
    c, start = held(25., upper_z=.12)
    r = c.step([0., 0.], .02, start, now=11.)
    np.testing.assert_allclose(r['pose'], start)
    assert 'outside the workspace' in r['warning']
