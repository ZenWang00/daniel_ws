import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.vision_worker import DEFAULT_CONFIG, KEYPOINT_CONFIG_SOURCE, VisionWorker, frame_from_request


def frame(frame_id=1):
    return dict(frame_id=frame_id, captured_at=float(frame_id)), dict(
        rgb=np.zeros((28, 28, 3), np.uint8), depth=np.full((28, 28), .5, np.float32),
        intrinsic=np.array([[100., 0, 14], [0, 100., 14], [0, 0, 1]]), T_base_camera=np.eye(4))


class Models:
    def __init__(self, config):
        self.ids = []
        self.calls = []
        self.config = config

    def segment(self, frame):
        self.calls.append(("segment", frame))
        return dict(masks=[dict(mask_id=2, area_px=784, bbox_xywh=[0, 0, 28, 28]),
                           dict(mask_id=7, area_px=1, bbox_xywh=[14, 14, 1, 1])],
                    numbered_masks_rgb=frame["views"][0]["rgb"])

    def propose(self, frame, selected_mask_ids):
        self.calls.append(("propose", frame, selected_mask_ids))
        return dict(candidates=[dict(id=5, world=[0, 0, .5], pixel_rc=[14, 14])],
                    mask_members={i: [5] for i in selected_mask_ids}, numbered_rgb=frame["views"][0]["rgb"],
                    raw_numbered_rgb=frame["views"][0]["rgb"],
                    keypoint_diagnostics=dict(schema_version=1, effective_config=self.config,
                                              counts=dict(raw_candidates=3, merged_candidates=1),
                                              per_mask=[], raw_candidates=[], final_candidates=[]))

    def initialize(self, frame, masks, ids):
        self.ids = ids
        return self.track(frame)

    def track(self, frame):
        return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"], ids=self.ids,
                    points=np.array([[0., 0., .5]]), masks=np.ones((1, 28, 28), bool))


class VisionTests(unittest.TestCase):
    def test_defaults_use_original_cup_task_overrides(self):
        # Original cup_pair_scene -> task_config(base, "cup_tray") overrides
        # the generic 5 / .06 YAML values at the recorded migration baseline.
        self.assertEqual(DEFAULT_CONFIG["num_candidates_per_mask"], 8)
        self.assertEqual(DEFAULT_CONFIG["min_dist_bt_keypoints"], .025)
        self.assertIn("7f1d398", KEYPOINT_CONFIG_SOURCE)
        self.assertIn("cup_tray", KEYPOINT_CONFIG_SOURCE)

    def segment(self, worker):
        metadata, _ = worker("segment", *frame())
        return {key: metadata[key] for key in ("frame_id", "captured_at", "frame_sha256")}

    def propose(self, worker):
        payload = self.segment(worker)
        return worker("propose", dict(payload, selected_mask_ids=[2]), {})

    def test_snapshot_copies_sensor_buffers(self):
        payload, arrays = frame()
        frozen = frame_from_request(payload, arrays)
        arrays["depth"][:] = 0
        self.assertEqual(float(frozen["views"][0]["depth"][0, 0]), .5)
        self.assertFalse(frozen["views"][0]["depth"].flags.writeable)

    def test_original_frame_identity_cannot_be_replaced(self):
        worker = VisionWorker(Models)
        payload, arrays = frame()
        metadata, _ = worker("segment", payload, arrays)
        worker("propose", dict(metadata, selected_mask_ids=[2]), {})
        arrays["depth"][:] = .6
        with self.assertRaisesRegex(ValueError, "differs"):
            worker("initialize", dict(payload, ids=[5], mask_ids=[2]), arrays)

    def test_single_cup_stable_ids_and_monotonic_frames(self):
        worker = VisionWorker(Models)
        self.propose(worker)
        metadata, arrays = worker("initialize", dict(frame_id=1, ids=[5], mask_ids=[2]), {})
        self.assertEqual(metadata["ids"], [5])
        self.assertEqual(arrays["points"].shape, (1, 3))
        metadata, _ = worker("track", *frame(2))
        self.assertEqual(metadata["ids"], [5])
        with self.assertRaisesRegex(ValueError, "monotonically"):
            worker("track", *frame(2))
        with self.assertRaisesRegex(ValueError, "once"):
            worker("propose", *frame(3))
        with self.assertRaisesRegex(ValueError, "once"):
            worker("segment", *frame(3))

    def test_measures_a_vessel_from_its_spout_back_and_handle_keypoints(self):
        from test_cups_silhouette import INTRINSIC, POT_KEYPOINTS, SHAPE, pot_view
        body, depth, pose = pot_view()

        class Scene(Models):
            points = POT_KEYPOINTS.copy()

            def propose(self, frame, selected_mask_ids):
                return dict(super().propose(frame, selected_mask_ids), mask_members={2: [5, 6, 7]})

            def track(self, frame):
                return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"], ids=self.ids,
                            points=self.points.copy(), masks=np.stack([body]*3), labels=body.astype(np.uint8))

        worker = VisionWorker(Scene)
        metadata, _ = worker("segment", dict(frame_id=1, captured_at=1.), dict(
            rgb=np.zeros((*SHAPE, 3), np.uint8), depth=depth, intrinsic=INTRINSIC, T_base_camera=pose))
        worker("propose", dict({key: metadata[key] for key in ("frame_id", "captured_at", "frame_sha256")},
                               selected_mask_ids=[2]), {})
        request = dict(frame_id=1, ids=[5, 6, 7], mask_ids=[2, 2, 2])
        with self.assertRaisesRegex(ValueError, "among the tracked"):
            worker("initialize", dict(request, shapes=dict(tubes=[dict(mask_id=2, vessel_ids=[5, 6, 9])],
                                                           cup_mask_ids=[])), {})
        payload, _ = worker("initialize", dict(request, shapes=dict(tubes=[dict(mask_id=2, vessel_ids=[5, 6, 7])],
                                                                    cup_mask_ids=[])), {})
        vessel = payload["shapes"]["tubes"]["2"]
        np.testing.assert_allclose(np.subtract(vessel["ahead"], vessel["tip"]), [.1, 0., 0.], atol=.01)
        np.testing.assert_allclose(vessel["grip"], POT_KEYPOINTS[2])
        Scene.points[0] = np.nan
        payload, _ = worker("track", dict(frame_id=2, captured_at=2.), dict(
            rgb=np.zeros((*SHAPE, 3), np.uint8), depth=depth, intrinsic=INTRINSIC, T_base_camera=pose))
        self.assertIn("not visible", payload["shapes"]["tubes"]["2"]["error"])

    def test_measures_the_named_objects_in_every_frame_and_reports_failures(self):
        from test_cups_silhouette import INTRINSIC, SHAPE, cup_view, tube_view
        cup, cup_depth, pose = cup_view()
        tip, top = [.25, -.05, -.02], [.25, -.05, .18]
        tube, tube_depth, _ = tube_view(tip, top, pose=pose)
        other_tip, other_top = [.25, .08, -.02], [.25, .08, .18]
        other, other_depth, _ = tube_view(other_tip, other_top, pose=pose)
        labels = np.where(tube, 1, np.where(cup, 2, np.where(other, 3, 0))).astype(np.uint8)
        arrays = dict(rgb=np.zeros((*SHAPE, 3), np.uint8), depth=np.minimum.reduce([cup_depth, tube_depth, other_depth]),
                      intrinsic=INTRINSIC, T_base_camera=pose)

        class Scene(Models):
            points = np.array([tip, top, [.42, .02, .06], other_tip, other_top])

            def segment(self, frame):
                result = super().segment(frame)
                return dict(result, masks=[*result["masks"], dict(mask_id=9, area_px=1, bbox_xywh=[0, 0, 1, 1])])

            def propose(self, frame, selected_mask_ids):
                return dict(super().propose(frame, selected_mask_ids), mask_members={2: [5, 6], 7: [8], 9: [10, 11]})

            def track(self, frame):
                return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"], ids=self.ids,
                            points=self.points, masks=np.ones((5, *SHAPE), bool), labels=labels)

        worker = VisionWorker(Scene)
        first = dict(frame_id=1, captured_at=1.)
        metadata, _ = worker("segment", first, arrays)
        worker("propose", dict(metadata, selected_mask_ids=[2, 7, 9]), {})
        request = dict(first, ids=[5, 6, 8, 10, 11], mask_ids=[2, 2, 7, 9, 9],
                       shapes=dict(tubes=[dict(mask_id=2, axis_ids=[[5, 6]]),
                                          dict(mask_id=9, axis_ids=[[10, 11]])], cup_mask_ids=[7]))
        with self.assertRaisesRegex(ValueError, "tracked masks"):
            worker("initialize", dict(request, shapes=dict(request["shapes"], cup_mask_ids=[4])), {})
        shapes = worker("initialize", request, {})[0]["shapes"]
        np.testing.assert_allclose(shapes["cups"]["7"]["center"], [.42, .02, .065], atol=.004)
        np.testing.assert_allclose(shapes["tubes"]["2"]["tip"], tip, atol=.005)
        np.testing.assert_allclose(shapes["tubes"]["9"]["tip"], other_tip, atol=.005)
        json.dumps(shapes, allow_nan=False)
        labels[labels == 2] = 0
        Scene.points = np.full((5, 3), np.nan)
        Scene.points[3:] = other_tip, other_top
        shapes = worker("track", dict(frame_id=2, captured_at=2.), arrays)[0]["shapes"]
        self.assertEqual(set(shapes["cups"]["7"]), {"error"})
        self.assertEqual(shapes["tubes"]["2"], dict(error="Tube keypoints are not visible"))
        np.testing.assert_allclose(shapes["tubes"]["9"]["top"], other_top, atol=.005)

    def test_frame_conventions_fail_closed(self):
        payload, arrays = frame()
        arrays["T_base_camera"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "rigid"):
            frame_from_request(payload, arrays)

    def test_tracking_cannot_change_calibration(self):
        worker = VisionWorker(Models)
        self.propose(worker)
        worker("initialize", dict(frame_id=1, ids=[5], mask_ids=[2]), {})
        payload, arrays = frame(2)
        arrays["T_base_camera"][0, 3] = .1
        with self.assertRaisesRegex(ValueError, "calibration"):
            worker("track", payload, arrays)

    def test_segment_has_no_keypoint_proposal_and_preserves_snapshot(self):
        worker = VisionWorker(Models)
        payload, arrays = frame()
        metadata, images = worker("segment", payload, arrays)
        self.assertEqual([record["mask_id"] for record in metadata["masks"]], [2, 7])
        self.assertEqual([call[0] for call in worker.models.calls], ["segment"])
        self.assertNotIn("candidates", metadata)
        self.assertEqual(set(images), {"rgb", "numbered_masks_rgb"})
        arrays["rgb"][:] = 255
        arrays["depth"][:] = .6
        proposed, proposed_images = worker("propose", dict(metadata, selected_mask_ids=[7, 2]), {})
        self.assertEqual(set(proposed["mask_members"]), {"2", "7"})
        self.assertEqual(proposed["frame_sha256"], metadata["frame_sha256"])
        self.assertFalse(proposed_images["rgb"].any())
        self.assertIs(worker.models.calls[0][1], worker.models.calls[1][1])
        self.assertEqual(float(worker.models.calls[1][1]["views"][0]["depth"][0, 0]), .5)
        self.assertEqual(worker.models.calls[1][2], [7, 2])
        diagnostics = proposed["keypoint_diagnostics"]
        self.assertEqual(diagnostics["frame_id"], metadata["frame_id"])
        self.assertEqual(diagnostics["captured_at"], metadata["captured_at"])
        self.assertEqual(diagnostics["frame_sha256"], metadata["frame_sha256"])
        self.assertEqual(diagnostics["selected_mask_ids"], [7, 2])
        self.assertEqual(diagnostics["counts"], dict(raw_candidates=3, merged_candidates=1))
        self.assertEqual(diagnostics["effective_config"], DEFAULT_CONFIG)
        self.assertEqual(diagnostics["parameter_overrides"], {})
        self.assertIn("raw_numbered_rgb", proposed_images)

    def test_log_separates_baseline_parameters_from_runtime_overrides(self):
        worker = VisionWorker(Models)
        payload, arrays = frame()
        payload["config"] = dict(num_candidates_per_mask=24, min_dist_bt_keypoints=.025, visual_tracking=True)
        metadata, _ = worker("segment", payload, arrays)
        source = {key: metadata[key] for key in ("frame_id", "captured_at", "frame_sha256")}
        diagnostics = worker("propose", dict(source, selected_mask_ids=[2]), {})[0]["keypoint_diagnostics"]
        self.assertEqual(diagnostics["parameter_overrides"], dict(
            num_candidates_per_mask=dict(source=8, effective=24),
            visual_tracking=dict(source=None, effective=True)))

    def test_proposal_requires_segmentation_and_initialization_requires_proposal(self):
        worker = VisionWorker(Models)
        with self.assertRaisesRegex(ValueError, "after segmentation"):
            worker("propose", dict(frame_id=1, selected_mask_ids=[2]), {})
        payload = self.segment(worker)
        with self.assertRaisesRegex(ValueError, "after proposal"):
            worker("initialize", dict(payload, ids=[5], mask_ids=[2]), {})
        worker("propose", dict(payload, selected_mask_ids=[2]), {})
        with self.assertRaisesRegex(ValueError, "once"):
            worker("propose", dict(payload, selected_mask_ids=[2]), {})

    def test_proposal_rejects_invalid_mask_ids_before_model_inference(self):
        for value in (None, [], [2, 2], [5], [True], [2.0], ["2"], [[2]], "2"):
            with self.subTest(selected=value):
                worker = VisionWorker(Models)
                payload = self.segment(worker)
                with self.assertRaisesRegex(ValueError, "distinct existing"):
                    worker("propose", dict(payload, selected_mask_ids=value), {})
                self.assertEqual([call[0] for call in worker.models.calls], ["segment"])

    def test_proposal_rejects_wrong_frame_time_and_digest(self):
        for extra in (dict(frame_id=2), dict(frame_id=True), dict(captured_at=2.),
                      dict(frame_sha256="wrong"), dict(frame_sha256=None)):
            with self.subTest(extra=extra):
                worker = VisionWorker(Models)
                payload = dict(self.segment(worker), selected_mask_ids=[2])
                payload.update(extra)
                with self.assertRaisesRegex(ValueError, "exact segmentation frame"):
                    worker("propose", payload, {})

    def test_proposal_rejects_replacement_arrays(self):
        worker = VisionWorker(Models)
        payload = self.segment(worker)
        _, arrays = frame()
        arrays["depth"][:] = .6
        with self.assertRaisesRegex(ValueError, "differs"):
            worker("propose", dict(payload, selected_mask_ids=[2]), arrays)

    def test_initialization_cannot_select_a_removed_mask_or_wrong_point(self):
        for ids, masks in (([5], [7]), ([6], [2]), ([True], [2]), ([5], [True])):
            with self.subTest(ids=ids, masks=masks):
                worker = VisionWorker(Models)
                self.propose(worker)
                with self.assertRaisesRegex(ValueError, "distinct original IDs"):
                    worker("initialize", dict(frame_id=1, ids=ids, mask_ids=masks), {})

    def test_multiple_sites_can_share_one_retained_object_mask(self):
        class MultiModels(Models):
            def propose(self, frame, selected_mask_ids):
                result = super().propose(frame, selected_mask_ids)
                result["candidates"] = [dict(id=i, world=[i*.01, 0, .5], pixel_rc=[14, i])
                                        for i in (5, 6, 7)]
                result["mask_members"] = {2: [5, 6, 7]}
                return result

            def track(self, frame):
                count = len(self.ids)
                return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"], ids=self.ids,
                            points=np.full((count, 3), .4), raw_points=np.full((count, 3), .5),
                            masks=np.ones((count, 28, 28), bool))

        worker = VisionWorker(MultiModels)
        self.propose(worker)
        metadata, arrays = worker("initialize", dict(frame_id=1, ids=[5, 6, 7], mask_ids=[2, 2, 2]), {})
        self.assertEqual(metadata["ids"], [5, 6, 7])
        self.assertEqual(arrays["masks"].shape, (3, 28, 28))
        np.testing.assert_array_equal(arrays["raw_points"], np.full((3, 3), .5))
        np.testing.assert_array_equal(arrays["points"], np.full((3, 3), .4))
        metadata, arrays = worker("track", *frame(2))
        self.assertEqual(metadata["ids"], [5, 6, 7])
        np.testing.assert_array_equal(arrays['raw_points'], np.full((3, 3), .5))

    def test_wrong_raw_point_shape_is_rejected_before_leaving_worker(self):
        class BrokenRaw(Models):
            def track(self, frame):
                result = super().track(frame)
                result['raw_points'] = np.zeros((2, 3))
                return result

        worker = VisionWorker(BrokenRaw)
        self.propose(worker)
        with self.assertRaisesRegex(ValueError, 'raw keypoint observation shape'):
            worker('initialize', dict(frame_id=1, ids=[5], mask_ids=[2]), {})

    def test_worker_rejects_background_membership_reintroduced_by_model(self):
        class BrokenModels(Models):
            def propose(self, frame, selected_mask_ids):
                result = super().propose(frame, selected_mask_ids)
                result["mask_members"][7] = [5]
                return result

        worker = VisionWorker(BrokenModels)
        payload = self.segment(worker)
        with self.assertRaisesRegex(ValueError, "only selected masks"):
            worker("propose", dict(payload, selected_mask_ids=[2]), {})

    def test_empty_proposals_return_diagnostics_before_runtime_aborts(self):
        class EmptyModels(Models):
            def propose(self, frame, selected_mask_ids):
                result = super().propose(frame, selected_mask_ids)
                result.update(candidates=[], mask_members={})
                result["keypoint_diagnostics"].update(
                    counts=dict(raw_candidates=0, merged_candidates=0),
                    empty_reason="SAM proposals contain no valid workspace keypoints")
                return result

        worker = VisionWorker(EmptyModels)
        metadata, images = self.propose(worker)
        self.assertEqual(metadata["candidates"], [])
        self.assertEqual(metadata["mask_members"], {})
        self.assertEqual(metadata["keypoint_diagnostics"]["counts"]["raw_candidates"], 0)
        self.assertIn("raw_numbered_rgb", images)
        # An empty observation cannot initialize a tracker even if a caller
        # ignores the runtime's explicit failure after saving the diagnostics.
        with self.assertRaisesRegex(ValueError, "distinct original IDs"):
            worker("initialize", dict(frame_id=1, ids=[5], mask_ids=[2]), {})


if __name__ == "__main__":
    unittest.main()
