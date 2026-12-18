import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.grasp_selection import (build_cloud, select_grasps, on_visible_cup,
                                  InvalidGraspError, NoFeasibleGraspError)
from cups.grasp_worker import GraspWorker, sample_cloud, PARAMETERS


def observation():
    return dict(depth=np.full((21, 61), .5, dtype=np.float32),
                intrinsic=np.array([[100., 0, 30], [0, 100., 10], [0, 0, 1]]),
                T_base_camera=np.eye(4))


def row(x, score=.5, z=.5):
    return np.r_[score, .03, .02, .02, np.eye(3).ravel(), [x, 0., z], -1.]


def validator(center, rotation, width, depth):
    return dict(pregrasp_pose_world=np.r_[center - [.07, 0, 0], [0, 0, 0, 1]],
                close_pose_world=np.r_[center, [0, 0, 0, 1]])


class SelectionTests(unittest.TestCase):
    def test_one_cup_nearest_feasible_not_maximum_score(self):
        arrays = observation()
        masks = np.ones((1, 21, 61), dtype=bool)
        grasps = select_grasps(np.array([row(.1, .99), row(0, .2)]), arrays, masks,
                               [43], [[0, 0, .5]], validator)
        self.assertEqual(grasps[0]["selected_index"], 1)
        self.assertEqual(grasps[0]["keypoint_index"], 43)
        self.assertEqual(grasps[0]["object_name"], "cup_01")

    def test_candidate_rejection_only_catches_declared_exception(self):
        arrays, masks = observation(), np.ones((1, 21, 61), dtype=bool)
        def reject_nearest(center, *args):
            if center[0] == 0:
                raise InvalidGraspError("IK unreachable")
            return validator(center, *args)
        selected = select_grasps(np.array([row(0), row(.1)]), arrays, masks,
                                 [1], [[0, 0, .5]], reject_nearest)
        self.assertEqual(selected[0]["selected_index"], 1)
        def broken(*args):
            raise RuntimeError("model configuration is broken")
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            select_grasps(np.array([row(0)]), arrays, masks, [1], [[0, 0, .5]], broken)

    def test_seed_depth_excludes_hidden_geometry(self):
        arrays = observation()
        mask = np.ones((21, 61), dtype=bool)
        visible = on_visible_cup(np.array([[0, 0, .5], [0, 0, .503], [0, 0, -.5]]),
                                 arrays["intrinsic"], arrays["depth"], mask)
        np.testing.assert_array_equal(visible, [True, False, False])

    def test_overlapping_masks_cannot_assign_seed_to_two_cups(self):
        arrays = observation()
        with self.assertRaises(NoFeasibleGraspError):
            select_grasps(np.array([row(0)]), arrays, np.ones((2, 21, 61), bool),
                          [1, 2], [[0, 0, .5], [.02, 0, .5]], validator)

    def test_backtracks_to_separated_per_cup_pregrasps(self):
        arrays = observation()
        masks = np.zeros((2, 21, 61), bool)
        masks[0, :, :31] = True
        masks[1, :, 31:] = True
        selected = select_grasps(np.array([row(0), row(.005), row(.05)]), arrays, masks,
                                 [9, 10], [[0, 0, .5], [.005, 0, .5]], validator)
        self.assertEqual([g["selected_index"] for g in selected], [0, 2])

    def test_cloud_keeps_context_not_only_mask_points(self):
        arrays = observation()
        masks = np.zeros((1, 21, 61), bool)
        masks[0, 10, 30] = True
        cloud, report = build_cloud(arrays, masks, [-1, -1, 0], [1, 1, 1])
        self.assertGreater(len(cloud), 1)
        self.assertEqual(report["cup_context_m"], .15)
        self.assertTrue(np.isfinite(cloud).all())

    def test_no_candidates_remains_failure(self):
        with self.assertRaises(NoFeasibleGraspError):
            select_grasps(np.empty((0, 17)), observation(), np.ones((1, 21, 61), bool),
                          [1], [[0, 0, .5]], validator)

    def test_seed_is_matched_optically_then_transformed_to_robot_base(self):
        arrays = observation()
        arrays["T_base_camera"][:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        arrays["T_base_camera"][:3, 3] = [.4, -.2, .1]
        selected = select_grasps(np.array([row(.1)]), arrays, np.ones((1, 21, 61), bool),
                                 [1], [[.4, -.1, .6]], validator)
        np.testing.assert_allclose(selected[0]["center_world"], [.4, -.1, .6])
        np.testing.assert_allclose(selected[0]["approach_world"], [0, 1, 0])

    def test_sampling_retains_all_short_cloud_points(self):
        cloud = np.array([[0, 0, .2], [.1, 0, .3]], dtype=np.float32)
        sampled, original = sample_cloud(cloud)
        self.assertEqual(sampled.shape, (PARAMETERS["num_points"], 3))
        np.testing.assert_array_equal(sampled[:2], cloud)
        np.testing.assert_array_equal(original, cloud)
        with self.assertRaises(ValueError):
            sample_cloud([[0, 0, float("nan")]])

    def test_detector_response_binds_rows_to_source_frame(self):
        worker = GraspWorker()
        worker.detect = lambda cloud: np.array([row(0)])
        metadata, arrays = worker("detect", dict(frame_id=12, captured_at=56.7),
                                  {"cloud": np.array([[0, 0, .5]])})
        self.assertEqual(metadata["frame_id"], 12)
        self.assertEqual(metadata["captured_at"], 56.7)
        self.assertEqual(arrays["rows"].shape, (1, 17))


if __name__ == "__main__":
    unittest.main()
