"""Cup openings and tube axes from rendered silhouettes and depth with known shapes."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cups.silhouette import WALL_M, BASE_M, OpeningTrack, _pixels, measure_opening, measure_tube, measure_vessel

SHAPE = 360, 640
INTRINSIC = np.array([[440., 0., 320.], [0., 440., 180.], [0., 0., 1.]])
TABLE = -.02


def camera(eye=(.0, -.45, .42), target=(.4, 0., .03)):
    """Optical frame looking at the target from above, like the fixed D405."""
    pose = np.eye(4)
    forward = np.subtract(target, eye)/np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = eye
    return pose


def rays(pose):
    v, u = np.mgrid[:SHAPE[0], :SHAPE[1]]
    optical = np.stack(((u-320.)/440., (v-180.)/440., np.ones(SHAPE)), axis=-1)
    return optical @ pose[:3, :3].T


def cylinder(eye, ray, start, end, radius):
    """Optical depth of an open cylinder's near and far side, inf where missed."""
    axis = np.subtract(end, start)
    length = np.linalg.norm(axis)
    axis = axis/length
    across = ray-(ray @ axis)[..., None]*axis
    offset = (eye-start)-((eye-start) @ axis)*axis
    a, b = np.sum(across**2, axis=-1), across @ offset
    root = b**2-a*(offset @ offset-radius**2)
    hits = []
    for sign in (-1., 1.):
        depth = np.where(root > 0., (-b+sign*np.sqrt(np.maximum(root, 0.)))/a, np.inf)
        along = (eye-start) @ axis+np.where(np.isfinite(depth), depth, 0.)*(ray @ axis)
        hits.append(np.where((along >= 0.) & (along <= length) & (depth > 0.), depth, np.inf))
    return hits


def disc(eye, ray, height, center, radius, hole=0.):
    depth = (height-eye[2])/ray[..., 2]
    point = eye[:2]+depth[..., None]*ray[..., :2]
    distance = np.linalg.norm(point-center, axis=-1)
    return np.where((distance <= radius) & (distance >= hole), depth, np.inf)


def cup_view(center=(.42, .02), rim=.065, radius=.039, pose=None, wall=WALL_M):
    pose = camera() if pose is None else pose
    eye, ray = pose[:3, 3], rays(pose)
    base = [*center, TABLE]
    outer = cylinder(eye, ray, base, [*center, rim], radius)
    inner = cylinder(eye, ray, [*center, TABLE+BASE_M], [*center, rim], radius-wall)
    cup = np.min([outer[0], inner[1], disc(eye, ray, rim, center, radius, radius-wall),
                  disc(eye, ray, TABLE+BASE_M, center, radius-wall)], axis=0)
    table = (TABLE-eye[2])/ray[..., 2]
    return np.isfinite(cup) & (cup < table), np.minimum(cup, table), pose


@pytest.mark.parametrize('center, rim, radius', [((.42, .02), .065, .039), ((.36, .12), .065, .035), ((.48, -.08), .10, .045)])
def test_opening_matches_the_rendered_cup(center, rim, radius):
    mask, depth, pose = cup_view(center, rim, radius)
    depth = depth+np.random.default_rng(0).normal(0., .001, SHAPE)
    opening = measure_opening(mask, depth, INTRINSIC, pose)
    np.testing.assert_allclose(opening['center'], [*center, rim], atol=.004)
    assert opening['radius_m'] == pytest.approx(radius-WALL_M, abs=.0025)
    assert opening['floor_z'] == pytest.approx(TABLE+BASE_M, abs=.006)


def test_far_rim_that_reads_the_table_behind_does_not_move_the_opening():
    """The error seen on the robot: edge pixels of the far rim carry the background depth."""
    mask, depth, pose = cup_view()
    clean = measure_opening(mask, depth, INTRINSIC, pose)
    table = (TABLE-pose[2, 3])/rays(pose)[..., 2]
    import cv2
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    upper = np.zeros(SHAPE, bool)
    upper[:np.nonzero(mask)[0].min()+18] = True
    depth = np.where(edge & upper, table, depth)
    np.testing.assert_allclose(measure_opening(mask, depth, INTRINSIC, pose)['center'], clean['center'], atol=.002)


def test_missing_depth_inside_the_cup_is_tolerated():
    mask, depth, pose = cup_view()
    clean = measure_opening(mask, depth, INTRINSIC, pose)
    holes = np.random.default_rng(1).random(SHAPE) < .3
    opening = measure_opening(mask, np.where(holes, 0., depth), INTRINSIC, pose)
    np.testing.assert_allclose(opening['center'], clean['center'], atol=.003)


def test_unusable_views_are_refused():
    mask, depth, pose = cup_view()
    with pytest.raises(ValueError):
        measure_opening(np.zeros(SHAPE, bool), depth, INTRINSIC, pose)
    with pytest.raises(ValueError):
        measure_opening(mask, np.zeros(SHAPE), INTRINSIC, pose)
    box = np.zeros(SHAPE, bool)
    box[150:210, 290:350] = True
    with pytest.raises(ValueError):
        measure_opening(box, depth, INTRINSIC, pose)


def tube_view(tip, top, radius=.008, pose=None):
    pose = camera() if pose is None else pose
    eye, ray = pose[:3, 3], rays(pose)
    near = cylinder(eye, ray, np.asarray(tip, float), np.asarray(top, float), radius)[0]
    table = (TABLE-eye[2])/ray[..., 2]
    return np.isfinite(near) & (near < table), np.minimum(near, table), pose


@pytest.mark.parametrize('tip, top', [((.3, -.05, TABLE), (.3, -.05, .20)),
                                      ((.25, .0, .05), (.40, -.06, .22)),
                                      ((.30, .05, -.012), (.48, -.05, -.012))])
def test_tube_axis_ends_and_radius_from_short_misplaced_keypoints(tip, top):
    tip, top = np.array(tip), np.array(top)
    mask, depth, pose = tube_view(tip, top)
    axis = (top-tip)/np.linalg.norm(top-tip)
    toward_camera = .008*(pose[:3, 3]-tip)/np.linalg.norm(pose[:3, 3]-tip)
    # Keypoints lie on the near surface, 2 cm short of both ends.
    tube = measure_tube(mask, depth, INTRINSIC, pose, tip+.02*axis+toward_camera, top-.02*axis+toward_camera)
    np.testing.assert_allclose(tube['tip'], tip, atol=.005)
    np.testing.assert_allclose(tube['top'], top, atol=.012)  # Seen at a slant, the far edge of the end adds to it.
    measured = tube['top']-tube['tip']
    assert np.degrees(np.arccos(measured @ axis/np.linalg.norm(measured))) < 1.5
    assert tube['radius_m'] == pytest.approx(.008, abs=.001)
    assert tube['tip_radius_m'] == pytest.approx(.008, abs=.0015)


def test_hidden_tube_end_shows_as_a_shorter_tube():
    tip, top = np.array([.3, -.05, TABLE]), np.array([.3, -.05, .20])
    mask, depth, pose = tube_view(tip, top)
    whole = measure_tube(mask, depth, INTRINSIC, pose, tip, top)
    rows = np.nonzero(mask)[0]
    mask[rows.max()-25:] = False
    assert measure_tube(mask, depth, INTRINSIC, pose, tip, top)['length_m'] < whole['length_m']-.02


def test_gap_from_the_hand_does_not_change_the_tube():
    tip, top = np.array([.3, -.05, TABLE]), np.array([.3, -.05, .20])
    mask, depth, pose = tube_view(tip, top)
    whole = measure_tube(mask, depth, INTRINSIC, pose, tip, top)
    rows = np.nonzero(mask)[0]
    middle = (rows.min()+rows.max())//2
    mask[middle-20:middle+20] = False
    gap = measure_tube(mask, depth, INTRINSIC, pose, tip, top)
    np.testing.assert_allclose(gap['tip'], whole['tip'], atol=.002)
    np.testing.assert_allclose(gap['top'], whole['top'], atol=.002)


def opening(x, **changes):
    return dict(dict(center=np.array([x, 0., .06]), radius_m=.034, outer_radius_m=.038, floor_z=-.015, area_m2=.008), **changes)


def test_track_needs_agreeing_views_and_then_ignores_single_ones():
    track = OpeningTrack()
    for x in (.40, .43, .401, .402, .4):
        assert not track.add(opening(x))
    assert track.value is None
    assert not track.add(opening(.399))
    assert track.add(opening(.4005)) and track.value['center'][0] == pytest.approx(.4005, abs=.001)
    first = track.value
    for x in (.45, .4, .4, .4, .404, .4):
        track.add(opening(x))
    assert track.value is first  # An odd view and small noise leave it unchanged.
    for _ in range(4):
        assert not track.add(opening(.45))
    assert track.add(opening(.45)) and track.value['center'][0] == .45


POT_KEYPOINTS = np.array([[.368, 0., .085], [.22, 0., .07], [.22, 0., .04]])  # Spout, back and handle.


def pot_view():
    """A pot body with a spout to the right and a handle to the left."""
    body, body_depth, pose = tube_view((.30, 0., TABLE), (.30, 0., .09), radius=.035)
    spout_mask, spout_depth, _ = tube_view((.33, 0., .07), (.37, 0., .08), radius=.006, pose=pose)
    handle_mask, handle_depth, _ = tube_view((.22, 0., .02), (.22, 0., .08), radius=.008, pose=pose)
    return body | spout_mask | handle_mask, np.minimum.reduce([body_depth, spout_depth, handle_depth]), pose


def test_standing_vessel_gives_spout_direction_and_height_despite_a_bad_spout_pixel():
    mask, depth, pose = pot_view()
    spout, back, grip = POT_KEYPOINTS
    column, row = np.rint(_pixels(spout[None], INTRINSIC, pose)[0]).astype(int)
    depth[row, column] += .3  # The keypoint's own pixel reads the table behind.
    vessel = measure_vessel(mask, depth, INTRINSIC, pose, spout, back, grip)
    np.testing.assert_allclose(vessel['tip'], spout, atol=.008)
    np.testing.assert_allclose(vessel['top']-vessel['tip'], [0., 0., .1], atol=1e-12)
    np.testing.assert_allclose(vessel['ahead']-vessel['tip'], [.1, 0., 0.], atol=.006)
    assert vessel['length_m'] == pytest.approx(vessel['tip'][2]-TABLE, abs=.008)
    with pytest.raises(ValueError, match='pouring direction'):
        measure_vessel(mask, depth, INTRINSIC, pose, spout, spout-[0., 0., .05], grip)
    with pytest.raises(ValueError, match='not visible enough'):
        measure_vessel(np.zeros_like(mask), depth, INTRINSIC, pose, spout, back, grip)
