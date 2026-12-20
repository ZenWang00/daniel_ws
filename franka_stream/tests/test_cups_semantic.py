"""Mocked semantic contracts; these tests do not validate model visual recognition."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.semantic import INSTRUCTION, TASK, validate_selection, select_cups


def proposal():
    return dict(frame_id=10, candidates=[dict(id=3, world=[0, 0, .5], pixel_rc=[10, 30]),
                                         dict(id=8, world=[.1, 0, .5], pixel_rc=[10, 5])],
                mask_members={"2": [3], "9": [8]})


def response():
    return dict(status="ok", note="", candidates=[dict(mask_id=2, keypoint_index=3, weight=.5),
                                                   dict(mask_id=9, keypoint_index=8, weight=.5)])


def cylinder_response():
    return dict(status="ok", note="Black cylinder visible surface.",
                candidates=[dict(mask_id=2, keypoint_index=3, weight=1.)])


def api_response(value):
    envelope = dict(model="test", choices=[dict(message=dict(content=json.dumps(value)))])
    return io.BytesIO(json.dumps(envelope).encode())


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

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
        with self.assertRaisesRegex(ValueError, "another .*selected keypoint"):
            validate_selection(response(), evidence)

    def test_single_cylinder_policy_preserves_source_ids_and_normalizes_weight(self):
        data = cylinder_response()
        data["candidates"][0]["weight"] = .4
        selected = validate_selection(data, proposal(), object_prefix="cylinder", expected_count=1)
        self.assertEqual(selected, [dict(mask_id=2, keypoint_index=3, weight=1., object_name="cylinder_01")])

    def test_single_cylinder_policy_rejects_empty_and_multiple_objects(self):
        for candidates in ([], response()["candidates"]):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                validate_selection(dict(cylinder_response(), candidates=candidates), proposal(),
                                   object_prefix="cylinder", expected_count=1)

    def test_request_uses_black_cylinder_task_without_changing_proposal_geometry(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8),
                  "rgb": np.ones((30, 40, 3), np.uint8)}
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=api_response(cylinder_response())) as api:
                selected = select_cups(proposal(), arrays, directory, {"OPENAI_API_KEY": "test-key"})
            self.assertEqual(TASK, "抓取一个黑色圆柱体")
            self.assertEqual(selected[0]["object_name"], "cylinder_01")
            body = json.loads(api.call_args.args[0].data)
            content = body["messages"][0]["content"]
            self.assertEqual([item["type"] for item in content], ["text", "image_url", "image_url"])
            context = json.loads(content[0]["text"])
            self.assertEqual(context["task"], TASK)
            self.assertEqual(context["instruction"], INSTRUCTION)
            self.assertEqual(context["candidates"], proposal()["candidates"])
            self.assertEqual(context["mask_members"], proposal()["mask_members"])
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            record = json.loads((Path(directory) / "cup_semantics.json").read_text())
            self.assertEqual(record["task"], TASK)
            for key, expected in dict(task=TASK, instruction=INSTRUCTION,
                                      object_prefix="cylinder", expected_count=1).items():
                self.assertEqual(record["selection_policy"][key], expected)

    def test_cached_decision_does_not_repeat_vlm_for_retry(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8)}
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=api_response(cylinder_response())) as api:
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

    def test_cache_rejects_changed_task_instruction_or_policy_without_api_or_overwrite(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8)}
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=api_response(cylinder_response())):
                select_cups(proposal(), arrays, directory, {"OPENAI_API_KEY": "test-key"})
            path = Path(directory) / "cup_semantics.json"
            original = path.read_bytes()
            with patch("urllib.request.urlopen") as api:
                for field, replacement in (("TASK", "抓取杯子"),
                                           ("INSTRUCTION", "Select a different kind of object.")):
                    with self.subTest(field=field), patch("cups.semantic." + field, replacement):
                        with self.assertRaisesRegex(ValueError, "Cannot replace"):
                            select_cups(proposal(), arrays, directory, {})
                        self.assertEqual(path.read_bytes(), original)
                for changed in (None, dict(task=TASK, instruction=INSTRUCTION,
                                            object_prefix="cup", expected_count=None)):
                    record = json.loads(original)
                    if changed is None:
                        record.pop("selection_policy")
                    else:
                        record["selection_policy"] = changed
                    path.write_text(json.dumps(record))
                    before = path.read_bytes()
                    with self.subTest(policy=changed), self.assertRaisesRegex(ValueError, "Cannot replace"):
                        select_cups(proposal(), arrays, directory, {})
                    self.assertEqual(path.read_bytes(), before)
            api.assert_not_called()

    def test_cached_response_still_requires_exactly_one_target(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8)}
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=api_response(cylinder_response())):
                select_cups(proposal(), arrays, directory, {"OPENAI_API_KEY": "test-key"})
            path = Path(directory) / "cup_semantics.json"
            record = json.loads(path.read_text())
            record["response"] = response()
            path.write_text(json.dumps(record))
            before = path.read_bytes()
            with patch("urllib.request.urlopen") as api, self.assertRaises(ValueError):
                select_cups(proposal(), arrays, directory, {})
            api.assert_not_called()
            self.assertEqual(path.read_bytes(), before)

    def test_insufficient_or_multiple_targets_are_not_saved_as_accepted(self):
        arrays = {"numbered_rgb": np.zeros((30, 40, 3), np.uint8)}
        cases = [dict(status="insufficient_evidence", candidates=[], note="No black cylinder is visible."),
                 dict(cylinder_response(), candidates=[]), response()]
        for value in cases:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                with patch("urllib.request.urlopen", return_value=api_response(value)), self.assertRaises(ValueError):
                    select_cups(proposal(), arrays, directory, {"OPENAI_API_KEY": "test-key"})
                self.assertFalse((Path(directory) / "cup_semantics.json").exists())


if __name__ == "__main__":
    unittest.main()
