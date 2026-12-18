from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.vision_worker import VisionWorker, frame_from_request


def frame(frame_id=1):
    return dict(frame_id=frame_id, captured_at=float(frame_id)), dict(
        rgb=np.zeros((28, 28, 3), np.uint8), depth=np.full((28, 28), .5, np.float32),
        intrinsic=np.array([[100., 0, 14], [0, 100., 14], [0, 0, 1]]), T_base_camera=np.eye(4))


class Models:
    def __init__(self, config):
        self.ids = []

    def propose(self, frame):
        return dict(candidates=[dict(id=5, world=[0, 0, .5], pixel_rc=[14, 14])],
                    mask_members={2: [5]}, numbered_rgb=frame["views"][0]["rgb"])

    def initialize(self, frame, masks, ids):
        self.ids = ids
        return self.track(frame)

    def track(self, frame):
        return dict(frame_id=frame["frame_id"], captured_at=frame["captured_at"], ids=self.ids,
                    points=np.array([[0., 0., .5]]), masks=np.ones((1, 28, 28), bool))


class VisionTests(unittest.TestCase):
    def test_snapshot_copies_sensor_buffers(self):
        payload, arrays = frame()
        frozen = frame_from_request(payload, arrays)
        arrays["depth"][:] = 0
        self.assertEqual(float(frozen["views"][0]["depth"][0, 0]), .5)
        self.assertFalse(frozen["views"][0]["depth"].flags.writeable)

    def test_original_frame_identity_cannot_be_replaced(self):
        worker = VisionWorker(Models)
        payload, arrays = frame()
        worker("propose", payload, arrays)
        arrays["depth"][:] = .6
        with self.assertRaisesRegex(ValueError, "differs"):
            worker("initialize", dict(payload, ids=[5], mask_ids=[2]), arrays)

    def test_single_cup_stable_ids_and_monotonic_frames(self):
        worker = VisionWorker(Models)
        worker("propose", *frame())
        metadata, arrays = worker("initialize", dict(frame_id=1, ids=[5], mask_ids=[2]), {})
        self.assertEqual(metadata["ids"], [5])
        self.assertEqual(arrays["points"].shape, (1, 3))
        metadata, _ = worker("track", *frame(2))
        self.assertEqual(metadata["ids"], [5])
        with self.assertRaisesRegex(ValueError, "monotonically"):
            worker("track", *frame(2))
        with self.assertRaisesRegex(ValueError, "once"):
            worker("propose", *frame(3))

    def test_frame_conventions_fail_closed(self):
        payload, arrays = frame()
        arrays["T_base_camera"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "rigid"):
            frame_from_request(payload, arrays)

    def test_tracking_cannot_change_calibration(self):
        worker = VisionWorker(Models)
        worker("propose", *frame())
        worker("initialize", dict(frame_id=1, ids=[5], mask_ids=[2]), {})
        payload, arrays = frame(2)
        arrays["T_base_camera"][0, 3] = .1
        with self.assertRaisesRegex(ValueError, "calibration"):
            worker("track", payload, arrays)


if __name__ == "__main__":
    unittest.main()
