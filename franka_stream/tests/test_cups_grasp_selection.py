import json
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.grasp_selection import (audit_visible_cups, build_cloud, generation_masks, select_grasps, on_visible_cup,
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
    def test_single_cylinder_retains_identity_through_geometry_and_control(self):
        from cups.control import Controller
        arrays, masks = observation(), np.ones((1, 21, 61), dtype=bool)
        diagnostics = {}
        grasps = select_grasps(np.array([row(.1, .99), row(0, .2)]), arrays, masks,
                               [43], [[0, 0, .5]], validator,
                               object_names=['cylinder_01'], diagnostics=diagnostics)
        self.assertEqual(grasps[0]['object_name'], 'cylinder_01')
        self.assertEqual(grasps[0]['selected_index'], 1)
        self.assertEqual(diagnostics['surface_matching']['cups'][0]['object_name'], 'cylinder_01')
        self.assertEqual(diagnostics['separation_checks'], [])
        controller = Controller(grasps, [1.], [1, 0, 0])
        result = controller.step([0., 0.], False, True,
                                 dict(pose=np.array([-.1, 0., .5, 0., 0., 0., 1.])))
        np.testing.assert_allclose(result['confidence'], [1.])
        self.assertEqual(result['phase'], 'approach')
        self.assertIsNone(result['gripper'])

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

    def test_surface_audit_matches_existing_test_and_explains_all_rejection_stages(self):
        arrays = observation()
        masks = np.zeros((2, 21, 61), bool)
        masks[0, :, :31] = True
        masks[1, :, 30:50] = True  # Column 30 is deliberately ambiguous.
        arrays['depth'][10, 28] = np.nan
        arrays['depth'][10, 27] = 0.
        xyz = np.array([[np.nan, 0., .5], [0., 0., -.5], [10., 0., .5],
                        [.14, 0., .5], [0., 0., .5], [-.01, 0., .5],
                        [-.015, 0., .5], [-.00503, 0., .503], [-.005, 0., .5]])
        report = audit_visible_cups(xyz, arrays, masks, [7, 11])
        unique = masks & (masks.sum(axis=0) == 1)
        for slot, cup in enumerate(report['cups']):
            expected = on_visible_cup(xyz, arrays['intrinsic'], arrays['depth'], unique[slot])
            self.assertEqual([record['accepted'] for record in cup['rows']], expected.tolist())
            self.assertEqual(cup['accepted_count'], int(expected.sum()))
            self.assertEqual(sum(cup['rejection_counts'].values()) + cup['accepted_count'], len(xyz))
        rows = report['cups'][0]['rows']
        self.assertEqual([record['rejection_reason'] for record in rows],
            ['nonfinite', 'nonpositive_z', 'out_of_image', 'outside_mask', 'ambiguous_mask',
             'invalid_depth', 'invalid_depth', 'depth_mismatch', None])
        self.assertEqual(rows[4]['raw_mask_slots'], [0, 1])
        self.assertIsNone(rows[4]['unique_mask_slot'])
        self.assertEqual(rows[8]['pixel_rc'], [10, 29])
        self.assertEqual(rows[8]['unique_mask_slot'], 0)
        self.assertIsNone(rows[0]['optical_xyz_m'][0])
        json.dumps(report, allow_nan=False)
        summary = audit_visible_cups(xyz, arrays, masks, [7, 11], include_rows=False)
        for detailed, counts in zip(report['cups'], summary['cups']):
            self.assertNotIn('rows', counts)
            self.assertNotIn('accepted_row_indices', counts)
            self.assertEqual(detailed['rejection_counts'], counts['rejection_counts'])
            self.assertEqual(detailed['accepted_count'], counts['accepted_count'])

    def test_surface_audit_preserves_original_depth_threshold_dtype_arithmetic(self):
        arrays = observation()
        masks = np.ones((1, 21, 61), bool)
        for dtype in (np.float32, np.float64):
            # Include values straddling 2 mm plus the existing zero-depth edge
            # case; diagnostics must not tighten the original surface filter.
            for observed in (0., .5):
                arrays['depth'][:] = observed
                xyz = np.array([[0., 0., observed + delta]
                                for delta in (.0019999, .002, .0020001)], dtype=dtype)
                audit = audit_visible_cups(xyz, arrays, masks, [0])
                expected = on_visible_cup(xyz, arrays['intrinsic'], arrays['depth'], masks[0])
                self.assertEqual([r['accepted'] for r in audit['cups'][0]['rows']], expected.tolist())

    def test_first_missing_cup_still_audits_other_cups_without_validator_calls(self):
        arrays = observation()
        masks = np.zeros((3, 21, 61), bool)
        masks[0, :, :10] = True
        masks[1, :, 10:20] = True
        masks[2, :, 20:] = True
        calls, diagnostic = [], {}
        def never(*args):
            calls.append(args)
            return validator(*args)
        with self.assertRaisesRegex(NoFeasibleGraspError, 'surface of cup_01'):
            select_grasps(np.array([row(0)]), arrays, masks, [1, 2, 3],
                          [[-.12, 0, .5], [-.08, 0, .5], [0, 0, .5]], never, diagnostics=diagnostic)
        self.assertEqual(calls, [])
        self.assertEqual([c['accepted_count'] for c in diagnostic['surface_matching']['cups']], [0, 0, 1])
        self.assertEqual(diagnostic['missing_surface_cups'], ['cup_01', 'cup_02'])
        self.assertEqual(diagnostic['validation']['0']['status'], 'not_tested')
        self.assertEqual(diagnostic['status'], 'error')
        self.assertEqual(diagnostic['error']['type'], 'NoFeasibleGraspError')
        json.dumps(diagnostic, allow_nan=False)

    def test_diagnostics_preserve_rejection_order_and_do_not_evaluate_unused_candidate(self):
        arrays, masks = observation(), np.ones((1, 21, 61), bool)
        candidates = np.array([row(.1), row(0), row(.05)])
        sequences = []
        results = []
        diagnostic = {}
        for log in (None, diagnostic):
            calls = []
            def reject_nearest(center, *args):
                calls.append(float(center[0]))
                if center[0] == 0:
                    raise InvalidGraspError('IK residual too large')
                return validator(center, *args)
            results.append(select_grasps(candidates, arrays, masks, [5], [[0, 0, .5]],
                                         reject_nearest, diagnostics=log))
            sequences.append(calls)
        self.assertEqual(results[0], results[1])
        self.assertEqual(sequences, [[0., .05], [0., .05]])
        self.assertEqual(diagnostic['validator_call_order'], [1, 2])
        self.assertEqual(diagnostic['candidate_order'][0]['row_indices'], [1, 2, 0])
        self.assertEqual(diagnostic['validation']['1']['reason'], 'IK residual too large')
        self.assertEqual(diagnostic['validation']['2']['status'], 'accepted')
        self.assertEqual(diagnostic['validation']['0']['status'], 'not_tested')
        self.assertEqual(diagnostic['selected_indices'], [2])
        json.dumps(diagnostic, allow_nan=False)

    def test_error_and_empty_paths_leave_serializable_selection_report(self):
        arrays, masks = observation(), np.ones((1, 21, 61), bool)
        diagnostic = {}
        def broken(*args):
            raise RuntimeError('robot snapshot is stale')
        with self.assertRaisesRegex(RuntimeError, 'snapshot is stale'):
            select_grasps(np.array([row(0)]), arrays, masks, [1], [[0, 0, .5]], broken, diagnostics=diagnostic)
        self.assertEqual(diagnostic['validation']['0']['status'], 'error')
        self.assertEqual(diagnostic['validator_call_order'], [0])
        self.assertEqual(diagnostic['error']['type'], 'RuntimeError')
        json.dumps(diagnostic, allow_nan=False)
        diagnostic = {}
        with self.assertRaisesRegex(NoFeasibleGraspError, 'returned no candidates'):
            select_grasps(np.empty((0, 17)), arrays, masks, [1], [[0, 0, .5]], validator, diagnostics=diagnostic)
        self.assertEqual(diagnostic['surface_matching']['row_count'], 0)
        self.assertEqual(diagnostic['missing_surface_cups'], ['cup_01'])
        json.dumps(diagnostic, allow_nan=False)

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
        diagnostic = {}
        repeated = select_grasps(np.array([row(0), row(.005), row(.05)]), arrays, masks,
                                 [9, 10], [[0, 0, .5], [.005, 0, .5]], validator, diagnostics=diagnostic)
        self.assertEqual(repeated, selected)
        self.assertTrue(diagnostic['backtracking_started'])
        self.assertTrue(any(not check['accepted'] for check in diagnostic['separation_checks']))
        self.assertEqual(diagnostic['selected_indices'], [0, 2])

    def test_objects_without_a_grasp_can_be_left_out_unless_none_has_one(self):
        arrays = observation()
        masks = np.zeros((3, 21, 61), bool)
        masks[0, :, :10], masks[1, :, 10:31], masks[2, :, 31:] = True, True, True
        points = [[-.12, 0, .5], [0, 0, .5], [.05, 0, .5]]
        def only_right(center, *args):
            if center[0] < .04:
                raise InvalidGraspError('out of reach')
            return validator(center, *args)
        options = dict(object_names=['tube_01', 'tube_02', 'tube_03'], require_all=False)
        rows = np.array([row(0), row(.05)])
        found = select_grasps(rows, arrays, masks, [4, 5, 6], points, validator, **options)
        self.assertEqual([(g['object_name'], g['keypoint_index'], g['selected_index']) for g in found],
                         [('tube_02', 5, 0), ('tube_03', 6, 1)])
        np.testing.assert_allclose(found[0]['keypoint_world'], points[1])
        found = select_grasps(rows, arrays, masks, [4, 5, 6], points, only_right, **options)
        self.assertEqual([g['object_name'] for g in found], ['tube_03'])
        # Too close together for the stick to tell them apart: keep the first.
        found = select_grasps(np.array([row(0), row(.005)]), arrays, masks, [4, 5, 6], points, validator, **options)
        self.assertEqual([g['object_name'] for g in found], ['tube_02'])
        with self.assertRaisesRegex(NoFeasibleGraspError, 'No feasible grasp for tube_01, tube_02, tube_03'):
            select_grasps(rows[:1], arrays, masks, [4, 5, 6], points, only_right, **options)
        with self.assertRaisesRegex(NoFeasibleGraspError, 'surface of tube_01, tube_02, tube_03'):
            select_grasps(np.array([row(0, z=.4)]), arrays, masks, [4, 5, 6], points, validator, **options)

    def test_cloud_keeps_context_not_only_mask_points(self):
        arrays = observation()
        masks = np.zeros((1, 21, 61), bool)
        masks[0, 10, 30] = True
        cloud, report = build_cloud(arrays, masks, [-1, -1, 0], [1, 1, 1])
        self.assertGreater(len(cloud), 1)
        self.assertEqual(report["cup_context_m"], .15)
        self.assertTrue(np.isfinite(cloud).all())

    def test_generation_ranges_grow_from_the_target_to_the_whole_cloud(self):
        arrays = observation()
        masks = np.zeros((1, 21, 61), bool)
        masks[0, 5:15, 30] = True
        cloud, _ = build_cloud(arrays, masks, [-1, -1, 0], [1, 1, 1])
        ranges = generation_masks(cloud, arrays, masks)
        self.assertEqual(ranges.shape, (4, len(cloud)))
        self.assertEqual(ranges.dtype, bool)
        self.assertTrue((ranges[:-1] <= ranges[1:]).all())  # Each range contains the previous one.
        self.assertTrue(ranges[-1].all())
        for row, limit in zip(ranges, (.03, .12, .15)):
            self.assertLessEqual(np.abs(cloud[row, 0]).max(), limit+1e-4)
        near = ranges[0]
        # A vertical 1-pixel strip at x=0; neighbouring pixels are 5 mm apart.
        self.assertTrue(near[on_visible_cup(cloud, arrays["intrinsic"], arrays["depth"], masks[0])].all())
        self.assertLessEqual(np.abs(cloud[near, 0]).max(), .0301)
        self.assertGreaterEqual(np.abs(cloud[near, 0]).max(), .0249)
        self.assertGreater(np.abs(cloud[~near, 0]).max(), .1)
        with self.assertRaises(NoFeasibleGraspError):
            generation_masks(cloud, arrays, np.zeros_like(masks))

    def test_half_turn_exchanges_the_jaws_and_keeps_the_approach(self):
        def turned(*args):
            return dict(validator(*args), half_turn=True)
        arguments = (np.array([row(0)]), observation(), np.ones((1, 21, 61), bool), [1], [[0, 0, .5]])
        plain, = select_grasps(*arguments, validator)
        half, = select_grasps(*arguments, turned)
        np.testing.assert_allclose(half["approach_world"], plain["approach_world"])
        np.testing.assert_allclose(np.array(half["rotation_world"])[:, 1:], -np.array(plain["rotation_world"])[:, 1:])
        self.assertEqual(half["center_world"], plain["center_world"])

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
        worker.detect = lambda cloud, generation_masks=None: np.array([row(0)])
        metadata, arrays = worker("detect", dict(frame_id=12, captured_at=56.7),
                                  {"cloud": np.array([[0, 0, .5]])})
        self.assertEqual(metadata["frame_id"], 12)
        self.assertEqual(metadata["captured_at"], 56.7)
        self.assertEqual(arrays["rows"].shape, (1, 17))


if __name__ == "__main__":
    unittest.main()
