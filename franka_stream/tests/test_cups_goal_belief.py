"""Eq. (2) target selection in both subtasks."""
import numpy as np
import pytest

from cups.control import GoalBeliefCupControl
from cups.insertion import InsertionControl
from ReKepLab.ReKep.goal_belief import GoalBelief
from test_cups_insertion import fixture

ANCHORS = np.array([[0., 0.], [.3, 0.]])


def written_out(prior, evidence, start, end, anchors):
    """Eq. (2) term by term, as printed in the paper."""
    travel = np.hypot(*(end-start))
    gamma = np.exp(-travel/.10)
    s_d = max(np.hypot(*(a-b)) for a in anchors for b in anchors)/np.log(3.)
    new, score = [], []
    for w, e, c in zip(prior, evidence, anchors):
        d, d_next = np.hypot(*(start-c)), np.hypot(*(end-c))
        new.append(gamma*e+(1-gamma)*(d-d_next)/travel)
        score.append(w*np.exp(-d_next/s_d+2.5*new[-1]))
    return np.array(score)/sum(score), np.array(new)


def test_belief_matches_the_written_equation_along_a_curved_path():
    prior, belief, evidence = [.2, .8], GoalBelief([.2, .8]), np.zeros(2)
    path = np.array([[.1+.15*np.cos(t), .2*np.sin(t)] for t in np.linspace(0., 4., 60)])
    for start, end in zip(path[:-1], path[1:]):
        expected, evidence = written_out(prior, evidence, start, end, ANCHORS)
        np.testing.assert_allclose(belief.update(start, end, ANCHORS), expected, atol=1e-13)
        np.testing.assert_allclose(belief.evidence, evidence, atol=1e-13)


def test_zero_travel_freezes_and_single_target_has_belief_one():
    belief = GoalBelief([.3, .7])
    belief.update([.1, .1], [.1, .05], ANCHORS)
    before = belief.belief.copy(), belief.evidence.copy()
    belief.update([.1, .05], [.1, .05], ANCHORS+.02)
    np.testing.assert_array_equal(before, (belief.belief, belief.evidence))
    np.testing.assert_allclose(GoalBelief([.4]).update([0, 0], [.1, 0], [[.2, 0.]]), [1.])


def test_evidence_does_not_depend_on_step_size():
    coarse, fine = GoalBelief([.5, .5]), GoalBelief([.5, .5])
    far = np.array([[10., 0.], [-10., 0.]])
    coarse.update([0, 0], [.1, 0], far)
    for i in range(100):
        fine.update([.001*i, 0], [.001*(i+1), 0], far)
    np.testing.assert_allclose(fine.evidence, coarse.evidence, atol=1e-12)


def test_insertion_belief_follows_the_cursor_and_holds_on_release():
    c, _, _, _, pose = fixture(2)
    c.step([0., 0.], .02, pose)
    reference = GoalBelief(c.core.prior)
    aim = c.mouths[1, :2]-c.core.u
    stick = c.core.table_mapping.T @ (aim/np.linalg.norm(aim))
    for _ in range(100):
        before = c.core.u.copy()
        pose = c.step(stick, .02, pose)['pose']
        reference.update(before, c.core.u, c.mouths[:, :2])
        np.testing.assert_allclose(c.beliefs, reference.belief, atol=1e-13)
    assert c.selected == 1
    held = c.beliefs
    for _ in range(20):
        c.step([0., 0.], .02, pose)
    np.testing.assert_array_equal(c.beliefs, held)


def test_grasp_steering_overturns_a_wrong_prior():
    q = [0., 0., 0., 1.]
    close = [[.5, -.1, .2, *q], [.5, .1, .2, *q]]
    core = GoalBeliefCupControl(close, close, [.2, .8], [1, 0, 0], approach_speed=.01)
    pose = np.array([.2, 0., .3, *q])
    core.step([0., 0.], pose, .02)
    assert core.current_index == 1
    for _ in range(1500):
        aim = np.array(close[0][:2])-pose[:2]
        pose, _ = core.step(core.table_mapping.T @ (aim/np.linalg.norm(aim)), pose, .02)
        if core.current_index == 0:
            break
    assert core.current_index == 0 and np.linalg.norm(pose[:2]-close[0][:2]) > .05


def test_nonpositive_prior_is_rejected():
    with pytest.raises(ValueError):
        GoalBelief([0., 1.])
