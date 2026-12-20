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


if __name__ == "__main__":
    unittest.main()
