"""CPU regression of real mask filtering and point generation; no model weights."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.vision_worker import DEFAULT_CONFIG, frame_from_request


VISION_DEPS = all(importlib.util.find_spec(name) for name in ("torch", "sklearn"))


@unittest.skipUnless(VISION_DEPS, "Run with the vision Python environment (torch and sklearn)")
class TaskMaskProposalTests(unittest.TestCase):
    def setUp(self):
        import torch
        from cups import vision_models
        self.module = vision_models
        self.config = dict(DEFAULT_CONFIG, device="cpu", min_dist_bt_keypoints=.01)
        self.model = vision_models.VisionModels(self.config)
        shape = (84, 84)
        arrays = dict(rgb=np.full((*shape, 3), 128, np.uint8), depth=np.full(shape, .5, np.float32),
                      intrinsic=np.array([[100., 0, 42], [0, 100., 42], [0, 0, 1]]),
                      T_base_camera=np.eye(4))
        self.frame = frame_from_request(dict(frame_id=31, captured_at=3.1), arrays)
        background, cup, handle, other = [np.zeros(shape, bool) for _ in range(4)]
        background[5:55, 5:70] = True
        cup[20:50, 20:48] = True
        handle[28:42, 45:60] = True
        cup |= handle
        other[60:75, 10:25] = True
        self.masks = [background, cup, handle, other]
        self.grid = torch.randn((1, 8, 6, 6), generator=torch.Generator().manual_seed(11))
        self.sam = self.enterContext(patch.object(vision_models, "_sam_masks", return_value=self.masks))
        self.dino = self.enterContext(patch.object(vision_models, "_load_dino", return_value=object()))
        self.features = self.enterContext(patch.object(vision_models, "_patch_grid", return_value=self.grid))

    def test_segmentation_runs_no_dino_and_keeps_original_ids_and_geometry(self):
        result = self.model.segment(self.frame)
        self.dino.assert_not_called()
        self.features.assert_not_called()
        self.assertEqual([item["mask_id"] for item in result["masks"]], [0, 1, 2, 3])
        self.assertEqual(result["masks"][2], dict(mask_id=2, area_px=210, bbox_xywh=[45, 28, 15, 14]))
        self.assertEqual(result["numbered_masks_rgb"].shape[1], 84)
        for i, original in enumerate(self.masks):
            np.testing.assert_array_equal(self.model.masks[i], original)
            self.assertFalse(self.model.masks[i].flags.writeable)
        self.masks[2][:] = False
        self.assertEqual(int(self.model.masks[2].sum()), 210)

    def test_only_selected_masks_generate_points_and_background_cannot_reenter(self):
        self.model.segment(self.frame)
        result = self.model.propose(self.frame, [2, 1])
        self.sam.assert_called_once()
        self.dino.assert_called_once()
        self.features.assert_called_once()
        # The handle (2) is part of the cup (1): one whole mask per object.
        self.assertEqual(set(self.model.masks), {1})
        self.assertEqual(set(result["mask_members"]), {1})
        self.assertTrue(result["candidates"])
        for point in result["candidates"]:
            rc = tuple(point["pixel_rc"])
            self.assertEqual(point["mask_id"], 1)
            self.assertTrue(self.masks[point["mask_id"]][rc])
            # All retained points are also inside a rejected background mask.
            self.assertTrue(self.masks[0][rc])
            self.assertIn(point["id"], result["mask_members"][1])
        diagnostics = result["keypoint_diagnostics"]
        self.assertEqual([r["mask_id"] for r in diagnostics["per_mask"]], [1])
        self.assertEqual(diagnostics["counts"]["raw_candidates"], 8)
        self.assertEqual(diagnostics["counts"]["selected_masks"], 2)
        self.assertEqual(diagnostics["counts"]["sampled_masks"], 1)
        self.assertEqual(diagnostics["sampled_mask_ids"], [1])
        self.assertEqual(diagnostics["dropped_part_masks"],
                         [dict(mask_id=2, inside_mask_id=1, containment=1., mask_pixels=210)])
        self.assertEqual(diagnostics["clustering"]["position_components"], 3)
        json.loads(json.dumps(diagnostics, allow_nan=False))
        self.assertEqual(diagnostics["counts"]["merged_candidates"], len(result["candidates"]))
        self.assertEqual(diagnostics["effective_config"], self.config)
        self.assertEqual(result["raw_numbered_rgb"].shape[1], self.frame["views"][0]["rgb"].shape[1])
        for point in diagnostics["raw_candidates"]:
            self.assertNotIn("id", point)
            self.assertEqual(point["mask_id"], 1)
            self.assertTrue(self.masks[point["mask_id"]][tuple(point["pixel_rc"])])
        for final, diagnostic in zip(result["candidates"], diagnostics["final_candidates"]):
            self.assertEqual({k: diagnostic[k] for k in final}, final)
            raw = diagnostics["raw_candidates"][diagnostic["source_raw_id"]]
            self.assertEqual(raw["pixel_rc"], final["pixel_rc"])
            self.assertEqual(raw["world"], final["world"])
        np.testing.assert_array_equal(self.model.masks[1], self.masks[1])

    def test_separate_and_partly_overlapping_objects_are_all_kept(self):
        shape = (20, 40)
        cup, tube, rim = [np.zeros(shape, bool) for _ in range(3)]
        cup[2:18, 2:20] = True
        rim[2:6, 2:20] = True
        tube[8:12, 14:38] = True  # Passes in front of the cup, only a quarter overlaps.
        kept, dropped = self.module._whole_object_masks({9: tube, 4: rim, 5: cup}, .5)
        self.assertEqual(list(kept), [9, 5])
        self.assertEqual([(d["mask_id"], d["inside_mask_id"]) for d in dropped], [(4, 5)])

    def test_unsampled_oversized_mask_cannot_remove_the_object_inside_it(self):
        background, cup = np.ones((20, 20), bool), np.zeros((20, 20), bool)
        cup[5:12, 5:12] = True
        kept, dropped = self.module._whole_object_masks({0: background, 3: cup}, .5)
        self.assertEqual(set(kept), {0, 3})
        self.assertEqual(dropped, [])

    def test_position_spreads_points_over_an_object_of_uniform_appearance(self):
        import torch
        # A plain tube: identical descriptors everywhere, so appearance alone
        # gives no reason to place a point near either end.
        rows, cols = np.indices((12, 120))
        xyz = np.stack([cols*.003, rows*.003, np.full(cols.shape, .5)], axis=-1)
        config = dict(self.config, min_dist_bt_keypoints=.008, max_mask_ratio=1.)
        diagnostics = {}
        self.module._propose_points(torch.ones((1, 8, 2, 9)), xyz, {18: np.ones(cols.shape, bool)},
                                    config, diagnostics)
        columns = np.sort([p["pixel_rc"][1] for p in diagnostics["raw_candidates"]])
        self.assertEqual(len(columns), config["num_candidates_per_mask"])
        # As in ReKep the representative is chosen by appearance only, so with
        # identical descriptors its place inside a cluster is arbitrary. Assert
        # the spread of the clusters, not an even spacing.
        self.assertGreater(np.ptp(columns), 60)
        self.assertGreaterEqual(len(set(columns)), 5)

    def test_single_mask_keeps_original_id_instead_of_renumbering(self):
        self.model.segment(self.frame)
        result = self.model.propose(self.frame, [3])
        self.assertEqual(set(result["mask_members"]), {3})
        self.assertTrue(all(point["mask_id"] == 3 for point in result["candidates"]))

    def test_mask_selection_is_required_before_dino_inference(self):
        self.model.segment(self.frame)
        for ids in ([], [True], [1, 1], [40], [[1]]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "distinct existing"):
                self.model.propose(self.frame, ids)
        self.dino.assert_not_called()

    def test_duplicate_stages_cannot_replace_cached_masks_or_points(self):
        self.model.segment(self.frame)
        with self.assertRaisesRegex(ValueError, "once"):
            self.model.segment(self.frame)
        self.model.propose(self.frame, [1])
        with self.assertRaisesRegex(ValueError, "once"):
            self.model.propose(self.frame, [2])

    def test_invalid_sam_mask_geometry_stops_before_keypoint_generation(self):
        self.sam.return_value = [np.ones((8, 8), bool)]
        with self.assertRaisesRegex(ValueError, "full-image coordinates"):
            self.model.segment(self.frame)
        self.dino.assert_not_called()

    def test_bandwidth_restoration_preserves_distinct_raw_candidates(self):
        # Six spatial features in two objects collapse at the migrated generic
        # bandwidth, but remain six distinct modes at the original task value.
        xyz = np.array([[[0., 0., .5], [.03, 0., .5], [.06, 0., .5]],
                        [[.3, 0., .5], [.33, 0., .5], [.36, 0., .5]]])
        masks = {i: np.arange(6).reshape(2, 3) == i for i in range(6)}
        original_config = dict(DEFAULT_CONFIG, device="cpu")
        current_diagnostics, generic_diagnostics = {}, {}
        restored = self.module._propose_points(self.grid, xyz, masks, original_config, current_diagnostics)
        generic = self.module._propose_points(self.grid, xyz, masks,
                                              dict(original_config, min_dist_bt_keypoints=.06),
                                              generic_diagnostics)
        self.assertEqual(len(restored), 6)
        self.assertEqual(len(generic), 2)
        for diagnostic in (current_diagnostics, generic_diagnostics):
            self.assertEqual(diagnostic["counts"]["raw_candidates"], 6)
            self.assertEqual(diagnostic["counts"]["unique_raw_pixels"], 6)
        self.assertEqual(restored, self.module._propose_points(self.grid, xyz, masks, original_config))
        # The final IDs retain the original column-then-row ordering.
        self.assertEqual([p["pixel_rc"] for p in restored],
                         [[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2]])
        self.assertEqual([p["id"] for p in restored], list(range(6)))
        for raw in current_diagnostics["raw_candidates"]:
            center = current_diagnostics["merge_centers"][raw["merge_cluster_id"]]
            self.assertEqual(center["source_raw_id"], raw["raw_id"])

    def test_workspace_diagnostics_count_overlapping_axis_rejections(self):
        xyz = np.full((3, 3, 3), .2)
        xyz[0, 0] = np.nan
        xyz[0, 1] = [-.1, .2, -.2]
        xyz[0, 2] = [.2, 1.1, .2]
        xyz[1, 0] = [.2, .2, 1.1]
        xyz[1, 1] = [1.1, 1.1, .2]
        config = dict(self.config, bounds_min=[0., 0., 0.], bounds_max=[1., 1., 1.], max_mask_ratio=1.)
        diagnostics = {}
        points = self.module._propose_points(self.grid, xyz, {4: np.ones((3, 3), bool)}, config, diagnostics)
        record = diagnostics["per_mask"][0]
        self.assertEqual(record["mask_pixels"], 9)
        self.assertEqual(record["valid_depth_pixels"], 8)
        self.assertEqual(record["workspace_pixels"], 4)
        self.assertEqual(record["workspace_rejected_pixels"], 4)
        self.assertEqual(record["below_bounds"], dict(x=1, y=0, z=1))
        self.assertEqual(record["above_bounds"], dict(x=1, y=2, z=1))
        self.assertEqual(record["raw_candidates"], 4)
        self.assertEqual(record["merged_source_candidates"], 1)
        self.assertEqual(len(points), 1)
        self.assertEqual(config["bounds_min"], [0., 0., 0.])

    def test_no_eligible_points_still_exposes_diagnostics_and_images(self):
        self.model.segment(self.frame)
        self.model.config = dict(self.config, bounds_min=[5., 5., 5.], bounds_max=[6., 6., 6.])
        result = self.model.propose(self.frame, [1, 2])
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["mask_members"], {})
        self.assertEqual(result["keypoint_diagnostics"]["counts"]["raw_candidates"], 0)
        self.assertIn("no valid workspace", result["keypoint_diagnostics"]["empty_reason"])
        self.assertEqual(result["raw_numbered_rgb"].shape[1], 84)
        self.assertEqual(result["numbered_rgb"].shape[:2], (84, 84))
        with self.assertRaisesRegex(ValueError, "no valid workspace"):
            self.module._propose_points(self.grid, np.full((3, 3, 3), np.nan),
                                         {1: np.ones((3, 3), bool)}, self.config)


@unittest.skipUnless(VISION_DEPS, "Run with the vision Python environment")
class MultiSiteTrackingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from cups import vision_models
        self.torch, self.module = torch, vision_models
        self.model = vision_models.VisionModels(dict(DEFAULT_CONFIG, device="cpu"))
        shape = (84, 84)
        arrays = dict(rgb=np.full((*shape, 3), 128, np.uint8), depth=np.full(shape, .5, np.float32),
                      intrinsic=np.array([[100., 0, 42], [0, 100., 42], [0, 0, 1]]),
                      T_base_camera=np.eye(4))
        self.arrays = arrays
        self.frame = frame_from_request(dict(frame_id=1, captured_at=1.), arrays)
        tube, cup = np.zeros(shape, bool), np.zeros(shape, bool)
        tube[20:40, 10:65] = True
        cup[50:80, 10:65] = True
        self.model.first_id = 1
        self.model.masks = {3: tube, 9: cup}
        pixels = [[30, 20], [30, 45], [60, 20], [60, 45], [73, 33]]
        xyz = vision_models.world_points(self.frame["views"][0])
        self.model.candidates = [dict(id=i, pixel_rc=pixel, world=xyz[tuple(pixel)].tolist())
                                 for i, pixel in enumerate(pixels)]
        self.model.first_grid = torch.ones((1, 8, 6, 6))
        self.enterContext(patch.object(self.model, "_reference_features",
                                      side_effect=lambda frame, points: torch.ones((len(points), 8))))
        self.enterContext(patch.object(vision_models, "_patch_grid",
                                      return_value=torch.ones((1, 8, 6, 6))))
        self.enterContext(patch.object(vision_models, "_cosine_map",
                                      side_effect=lambda grid, refs, shape: torch.ones((len(refs), *shape))))

        class Cutie:
            def __init__(self):
                self.calls = []
                self.labels = None

            def step(self, image, labels=None, **kwargs):
                self.calls.append(kwargs)
                if labels is not None:
                    self.labels = labels.clone()
                return torch.nn.functional.one_hot(self.labels, num_classes=3).permute(2, 0, 1).float()

        self.cutie = Cutie()
        self.enterContext(patch.object(vision_models, "_load_cutie", return_value=self.cutie))

    def initialize(self):
        return self.model.initialize(self.frame, [3, 3, 9, 9, 9], [0, 1, 2, 3, 4])

    def test_cutie_registers_each_mask_once_and_emits_per_site_masks(self):
        result = self.initialize()
        self.assertEqual(self.cutie.calls[0]["objects"], [1, 2])
        np.testing.assert_array_equal(self.model.site_labels, [1, 1, 2, 2, 2])
        self.assertEqual(result["masks"].shape, (5, 84, 84))
        np.testing.assert_array_equal(result["masks"][0], result["masks"][1])
        np.testing.assert_array_equal(result["masks"][2], result["masks"][4])
        np.testing.assert_array_equal(result["raw_points"], result["points"])

    def test_interleaved_object_sites_preserve_original_keypoint_order(self):
        ids = [2, 0, 3, 1, 4]
        result = self.model.initialize(self.frame, [9, 3, 9, 3, 9], ids)
        self.assertEqual(result['ids'], ids)
        np.testing.assert_array_equal(self.model.site_labels, [1, 2, 1, 2, 1])
        expected = [self.model.candidates[key]['world'] for key in ids]
        np.testing.assert_allclose(result['raw_points'], expected)
        tracked = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        self.assertEqual(tracked['ids'], ids)
        np.testing.assert_array_equal(tracked['masks'][0], tracked['masks'][2])
        np.testing.assert_array_equal(tracked['masks'][1], tracked['masks'][3])

    def test_overlap_of_distinct_masks_is_still_ambiguous(self):
        self.model.masks[9][30, 20] = True
        with self.assertRaisesRegex(ValueError, "unambiguously"):
            self.initialize()
        self.assertFalse(self.cutie.calls)

    def test_single_site_objects_keep_unrestricted_legacy_matching(self):
        self.model.initialize(self.frame, [3, 9], [0, 2])
        self.assertEqual(self.model.multi_site_groups, [])
        self.arrays["depth"][:] = .7
        result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        self.assertTrue(np.isfinite(result["raw_points"]).all())
        np.testing.assert_allclose(result["raw_points"][:, 2], .7, atol=1e-6)

    def test_uniform_features_do_not_merge_distinct_sites_and_raw_is_unsmoothed(self):
        initial = self.initialize()["points"].copy()
        self.arrays["depth"][:] = .52
        frame = frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays)
        result = self.model.track(frame)
        self.assertTrue(np.isfinite(result["raw_points"]).all())
        self.assertGreater(np.linalg.norm(result["raw_points"][0] - result["raw_points"][1]), .10)
        np.testing.assert_allclose(result["raw_points"][:, 2], .52, atol=1e-6)
        np.testing.assert_allclose(result["points"][:, 2], .51, atol=1e-6)
        np.testing.assert_allclose(result["points"], (initial + result["raw_points"])/2, atol=1e-6)

    def test_collapsed_geometry_is_invalid_and_cannot_change_tracking_seeds(self):
        self.assertTrue(self.model.validate_multi_site_geometry)
        initial = self.initialize()["points"].copy()
        with patch.object(self.module, "_robust_position", return_value=np.array([0., 0., .5])):
            result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        self.assertTrue(np.isnan(result["raw_points"]).all())
        self.assertTrue(np.isnan(result["points"]).all())
        np.testing.assert_array_equal(self.model.last_sites, initial)

    def test_geometry_validation_config_defaults_to_legacy_and_accepts_explicit_false(self):
        legacy = self.module.VisionModels(dict(DEFAULT_CONFIG, device="cpu"))
        functional = self.module.VisionModels(dict(DEFAULT_CONFIG, device="cpu",
                                                  validate_multi_site_geometry=False))
        self.assertTrue(legacy.validate_multi_site_geometry)
        self.assertFalse(functional.validate_multi_site_geometry)
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            self.module.VisionModels(dict(DEFAULT_CONFIG, device="cpu",
                                           validate_multi_site_geometry="false"))

    def test_functional_sites_keep_finite_estimates_and_update_seeds_without_shape_veto(self):
        self.model.validate_multi_site_geometry = False
        initial = self.initialize()["points"].copy()
        fake = [initial[0], initial[1], initial[2], initial[2], initial[2]]
        with patch.object(self.module, "_robust_position", side_effect=fake):
            result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        np.testing.assert_array_equal(result["raw_points"], fake)
        np.testing.assert_allclose(result["points"], (initial + fake) / 2.)
        np.testing.assert_array_equal(self.model.last_sites, fake)
        self.assertEqual(result["ids"], [0, 1, 2, 3, 4])
        self.assertEqual(result["masks"].shape, (5, 84, 84))

    def test_disabling_shape_veto_keeps_local_search_and_mask_membership(self):
        self.model.validate_multi_site_geometry = False
        self.initialize()
        self.arrays["depth"][:] = .7
        result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        self.assertTrue(np.isnan(result["raw_points"]).all())
        np.testing.assert_array_equal(result["masks"][0], self.cutie.labels.cpu().numpy() == 1)
        np.testing.assert_array_equal(result["masks"][2], self.cutie.labels.cpu().numpy() == 2)

    def test_distorted_rim_is_rejected_without_discarding_visible_tube_sites(self):
        initial = self.initialize()['points'].copy()
        fake = [initial[0], initial[1], initial[2], initial[2], initial[2]]
        with patch.object(self.module, '_robust_position', side_effect=fake):
            result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        np.testing.assert_array_equal(result['raw_points'][:2], initial[:2])
        self.assertTrue(np.isnan(result['raw_points'][2:]).all())
        self.assertTrue(np.isnan(result['points'][2:]).all())
        np.testing.assert_array_equal(self.model.last_sites[2:], initial[2:])

    def test_out_of_local_range_cannot_reappear_at_unrelated_surface(self):
        self.initialize()
        self.arrays["depth"][:] = .7
        result = self.model.track(frame_from_request(dict(frame_id=2, captured_at=2.), self.arrays))
        self.assertTrue(np.isnan(result["raw_points"]).all())


if __name__ == "__main__":
    unittest.main()
