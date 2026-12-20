"""CPU regression of real mask filtering and point generation; no model weights."""
import importlib.util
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
        self.assertEqual(set(self.model.masks), {1, 2})
        self.assertEqual(set(result["mask_members"]), {1, 2})
        self.assertTrue(result["candidates"])
        for point in result["candidates"]:
            rc = tuple(point["pixel_rc"])
            self.assertIn(point["mask_id"], {1, 2})
            self.assertTrue(self.masks[point["mask_id"]][rc])
            # All retained points are also inside a rejected background mask.
            self.assertTrue(self.masks[0][rc])
            self.assertIn(point["id"], result["mask_members"][1])
        # The nested handle remains available rather than becoming a separate object here.
        self.assertTrue(result["mask_members"][2])
        diagnostics = result["keypoint_diagnostics"]
        self.assertEqual([r["mask_id"] for r in diagnostics["per_mask"]], [1, 2])
        self.assertEqual(diagnostics["counts"]["raw_candidates"], 16)
        self.assertEqual(diagnostics["counts"]["merged_candidates"], len(result["candidates"]))
        self.assertEqual(diagnostics["effective_config"], self.config)
        self.assertEqual(result["raw_numbered_rgb"].shape[1], self.frame["views"][0]["rgb"].shape[1])
        for point in diagnostics["raw_candidates"]:
            self.assertNotIn("id", point)
            self.assertIn(point["mask_id"], {1, 2})
            self.assertTrue(self.masks[point["mask_id"]][tuple(point["pixel_rc"])])
        for final, diagnostic in zip(result["candidates"], diagnostics["final_candidates"]):
            self.assertEqual({k: diagnostic[k] for k in final}, final)
            raw = diagnostics["raw_candidates"][diagnostic["source_raw_id"]]
            self.assertEqual(raw["pixel_rc"], final["pixel_rc"])
            self.assertEqual(raw["world"], final["world"])
        for i in (1, 2):
            np.testing.assert_array_equal(self.model.masks[i], self.masks[i])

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


if __name__ == "__main__":
    unittest.main()
