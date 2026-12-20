import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.semantic import validate_selection, select_cups


def proposal():
    return dict(frame_id=10, candidates=[dict(id=3, world=[0, 0, .5], pixel_rc=[10, 30]),
                                         dict(id=8, world=[.1, 0, .5], pixel_rc=[10, 5])],
                mask_members={"2": [3], "9": [8]})


def response():
    return dict(status="ok", note="", candidates=[dict(mask_id=2, keypoint_index=3, weight=.5),
                                                   dict(mask_id=9, keypoint_index=8, weight=.5)])


class SemanticTests(unittest.TestCase):
    def test_initial_image_order_and_normalized_weights(self):
        selected = validate_selection(response(), proposal())
        self.assertEqual([x["keypoint_index"] for x in selected], [8, 3])
        self.assertEqual([x["object_name"] for x in selected], ["cup_01", "cup_02"])
        self.assertEqual(sum(x["weight"] for x in selected), 1)

    def test_single_cup_and_invalid_weights(self):
        data = response()
        data["candidates"] = [dict(mask_id=2, keypoint_index=3, weight=1.)]
        self.assertEqual(len(validate_selection(data, proposal())), 1)
        for weight in (0, -1, float("nan"), True):
            data["candidates"][0]["weight"] = weight
            with self.assertRaises(ValueError):
                validate_selection(data, proposal())

    def test_preserves_relative_vlm_scores_and_normalizes_once(self):
        data = response()
        data["candidates"][0]["weight"] = .6
        data["candidates"][1]["weight"] = .2
        selected = validate_selection(data, proposal())
        np.testing.assert_allclose([c["weight"] for c in selected], [.25, .75])

    def test_existing_identity_and_mask_ownership_required(self):
        data = response()
        data["candidates"][0]["keypoint_index"] = 999
        with self.assertRaises(ValueError):
            validate_selection(data, proposal())
        evidence = proposal()
        evidence["mask_members"]["2"].append(8)
        with self.assertRaisesRegex(ValueError, "another cup"):
            validate_selection(response(), evidence)

    def test_cached_decision_does_not_repeat_vlm_for_retry(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8)}
        body = json.dumps(dict(model="test", choices=[dict(message=dict(content=json.dumps(response())))]))
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=io.BytesIO(body.encode())) as api:
                first = select_cups(proposal(), arrays, directory, {"OPENAI_API_KEY": "test-key"})
                second = select_cups(proposal(), arrays, directory, {})
                self.assertEqual(first, second)
                self.assertEqual(api.call_count, 1)
                self.assertEqual(json.loads(api.call_args.args[0].data)['model'], 'gpt-6-astra')
            changed = proposal()
            changed["frame_id"] += 1
            with self.assertRaisesRegex(ValueError, "Cannot replace"):
                select_cups(changed, arrays, directory, {})
            self.assertNotIn("test-key", (Path(directory) / "cup_semantics.json").read_text())


if __name__ == "__main__":
    unittest.main()
