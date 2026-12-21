"""Contract tests; mocked responses do not establish real-model visual recall."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cups.mask_selection import select_task_masks, validate_mask_selection


def segment():
    return dict(frame_id=30, captured_at=12.5, frame_sha256="a" * 64, masks=[
        dict(mask_id=1, area_px=250, bbox_xywh=[4, 2, 18, 21]),
        dict(mask_id=7, area_px=40, bbox_xywh=[19, 4, 6, 10]),
        dict(mask_id=12, area_px=60, bbox_xywh=[3, 24, 26, 3]),
        dict(mask_id=24, area_px=500, bbox_xywh=[0, 0, 32, 15])])


def images():
    return dict(rgb=np.zeros((32, 32, 3), np.uint8),
                numbered_masks_rgb=np.ones((48, 32, 3), np.uint8))


def selection(ids=(1, 7)):
    return dict(status="ok", mask_ids=list(ids), note="Relevant object and part masks.")


def envelope(value=None, **extra_message):
    return dict(model="gpt-6-astra", choices=[dict(finish_reason="stop", message=dict(
        content=json.dumps(selection() if value is None else value), **extra_message))])


def response(value):
    return io.BytesIO(json.dumps(value).encode())


class MaskSelectionTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def call(self, task="抓取一个黑色圆柱体", payload=None, arrays=None, config=None):
        return select_task_masks(task, payload if payload is not None else segment(),
                                 arrays if arrays is not None else images(), self.root,
                                 {"OPENAI_API_KEY": "private-test-key"} if config is None else config)

    def test_request_has_both_images_astra_low_reasoning_and_strict_schema(self):
        with patch("urllib.request.urlopen", return_value=response(envelope())) as api:
            self.assertEqual(self.call(), [1, 7])
        request = api.call_args.args[0]
        self.assertEqual(api.call_args.kwargs["timeout"], 90)
        body = json.loads(request.data)
        self.assertEqual(body["model"], "gpt-6-astra")
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["max_completion_tokens"], 4096)
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        content = body["messages"][0]["content"]
        self.assertEqual([entry["type"] for entry in content], ["text", "image_url", "image_url"])
        context = json.loads(content[0]["text"])
        self.assertEqual(context["task"], "抓取一个黑色圆柱体")
        self.assertEqual(context["frame_sha256"], "a" * 64)
        self.assertEqual(context["masks"], segment()["masks"])
        self.assertTrue((self.root / "numbered_masks.png").is_file())
        saved = json.loads((self.root / "mask_selection.json").read_text())
        self.assertEqual(saved["mask_ids"], [1, 7])
        self.assertEqual(saved["frame_id"], 30)
        self.assertEqual(saved["requested_model"], "gpt-6-astra")
        self.assertEqual(saved["model"], "gpt-6-astra")
        self.assertGreaterEqual(saved["duration_s"], 0)
        self.assertNotIn("private-test-key", "".join(p.read_text() for p in self.root.glob("*.json")))

    def test_generic_cup_task_remains_supported_by_mask_selection_only(self):
        with patch("urllib.request.urlopen", return_value=response(envelope())) as api:
            self.assertEqual(self.call(task="抓取杯子"), [1, 7])
        context = json.loads(json.loads(api.call_args.args[0].data)["messages"][0]["content"][0]["text"])
        self.assertEqual(context["task"], "抓取杯子")
        self.assertNotIn("black cylinder", context["instruction"].lower())

    def test_generic_task_accepts_tool_and_container_masks_without_category_rule(self):
        task = "抓住桌上的笔，将笔插进一个杯子里"
        with patch("urllib.request.urlopen", return_value=response(envelope(selection([12, 1, 7])))) as api:
            self.assertEqual(self.call(task), [12, 1, 7])
        context = json.loads(json.loads(api.call_args.args[0].data)["messages"][0]["content"][0]["text"])
        self.assertEqual(context["task"], task)
        self.assertIn("exactly ONE mask per physical object", context["instruction"])
        self.assertNotIn("useful part masks", context["instruction"])
        self.assertNotIn("抓取杯子", context["instruction"])

    def test_ids_are_preserved_without_sorting_or_renumbering(self):
        self.assertEqual(validate_mask_selection(selection([12, 7, 1]), segment()), [12, 7, 1])

    def test_empty_unknown_repeated_or_noninteger_ids_fail(self):
        for ids in ([], [1, 1], [999], [True], [1.0], "1", [{}], [1, "7"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_mask_selection(dict(status="ok", mask_ids=ids, note=""), segment())

    def test_response_fields_status_and_note_are_validated(self):
        cases = [[], {}, dict(selection(), weights=[1]),
                 dict(selection(), status="unknown"), dict(selection(), note=1),
                 dict(status="insufficient_evidence", mask_ids=[], note="No suitable tool mask.")]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_mask_selection(value, segment())

    def test_invalid_snapshot_metadata_never_calls_api(self):
        cases = [dict(segment(), masks=[]), dict(segment(), frame_id=True),
                 dict(segment(), captured_at=float("nan")), dict(segment(), frame_sha256="bad"),
                 dict(segment(), masks=[segment()["masks"][0]] * 2)]
        with patch("urllib.request.urlopen") as api:
            for payload in cases:
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    self.call(payload=payload)
            with self.assertRaises(ValueError):
                self.call(task="  ")
        api.assert_not_called()

    def test_success_cache_avoids_repeated_api_even_without_credentials(self):
        with patch("urllib.request.urlopen", return_value=response(envelope())) as api:
            self.assertEqual(self.call(), self.call(config={}))
            api.assert_called_once()

    def test_cache_is_bound_to_task_model_frame_masks_and_both_images(self):
        with patch("urllib.request.urlopen", return_value=response(envelope())):
            self.call()
        original_record = (self.root / "mask_selection.json").read_bytes()
        different_rgb, different_atlas = images(), images()
        different_rgb["rgb"][0, 0] = [1, 2, 3]
        different_atlas["numbered_masks_rgb"][0, 0] = [3, 2, 1]
        different_masks = segment()
        different_masks["masks"][0]["area_px"] += 1
        changes = [dict(task="把笔放入杯子"),
                   dict(config={"MASK_SELECTION_MODEL": "other-model"}),
                   dict(payload=dict(segment(), frame_id=31)),
                   dict(payload=dict(segment(), captured_at=13.5)),
                   dict(payload=dict(segment(), frame_sha256="b" * 64)),
                   dict(payload=different_masks), dict(arrays=different_rgb), dict(arrays=different_atlas)]
        with patch("urllib.request.urlopen") as api:
            for changed in changes:
                with self.subTest(changed=changed.keys()), self.assertRaisesRegex(ValueError, "Cannot replace"):
                    self.call(**changed)
            with patch("cups.mask_selection.INSTRUCTION", "Different selection policy"):
                with self.assertRaisesRegex(ValueError, "Cannot replace"):
                    self.call()
        api.assert_not_called()
        self.assertEqual((self.root / "mask_selection.json").read_bytes(), original_record)

    def test_env_and_explicit_model_endpoint_configuration(self):
        os.environ.update(OPENAI_API_KEY="environment-key", OPENAI_BASE_URL="https://environment.example/v1/",
                          MASK_SELECTION_MODEL="environment-model")
        with patch("urllib.request.urlopen", return_value=response(envelope())) as api:
            self.call(config={"MASK_SELECTION_MODEL": "gpt-6-luna",
                              "OPENAI_BASE_URL": "https://configured.example/v1/"})
        req = api.call_args.args[0]
        self.assertEqual(req.full_url, "https://configured.example/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer environment-key")
        self.assertEqual(json.loads(req.data)["model"], "gpt-6-luna")
        self.assertEqual(json.loads(req.data)["reasoning_effort"], "none")
        self.assertNotIn("environment-key", (self.root / "mask_selection.json").read_text())

    def test_astra_snapshot_override_uses_supported_reasoning_and_records_actual_model(self):
        actual = envelope()
        actual["model"] = "gpt-6-astra-test-snapshot"
        with patch("urllib.request.urlopen", return_value=response(actual)) as api:
            self.call(config={"MASK_SELECTION_MODEL": "gpt-6-astra-test-snapshot",
                              "OPENAI_API_KEY": "private-test-key"})
        body = json.loads(api.call_args.args[0].data)
        self.assertEqual(body["reasoning_effort"], "low")
        saved = json.loads((self.root / "mask_selection.json").read_text())
        self.assertEqual(saved["requested_model"], "gpt-6-astra-test-snapshot")
        self.assertEqual(saved["model"], "gpt-6-astra-test-snapshot")

    def test_invalid_selection_is_diagnosed_and_not_cached(self):
        invalid = envelope(selection([999]))
        with patch("urllib.request.urlopen", side_effect=[response(invalid), response(envelope())]) as api:
            with self.assertRaisesRegex(ValueError, "absent"):
                self.call()
            self.assertFalse((self.root / "mask_selection.json").exists())
            failed = json.loads((self.root / "mask_selection_error.json").read_text())
            self.assertEqual(failed["response"]["mask_ids"], [999])
            self.assertEqual(failed["status"], "error")
            self.assertEqual(failed["frame_sha256"], "a" * 64)
            self.assertEqual(self.call(), [1, 7])
            self.assertEqual(api.call_count, 2)

    def test_refusal_truncation_and_malformed_output_do_not_fall_back(self):
        truncated = envelope()
        truncated["choices"][0]["finish_reason"] = "length"
        bad_content = envelope()
        bad_content["choices"][0]["message"]["content"] = "not JSON private-test-key"
        cases = [envelope(refusal="private-test-key"), truncated, {}, bad_content,
                 envelope(dict(status="insufficient_evidence", mask_ids=[], note="The tool has no mask."))]
        for body in cases:
            with self.subTest(body=body), patch("urllib.request.urlopen", return_value=response(body)):
                with self.assertRaises(ValueError):
                    self.call()
                self.assertFalse((self.root / "mask_selection.json").exists())
                text = (self.root / "mask_selection_error.json").read_text()
                self.assertNotIn("private-test-key", text)

    def test_transport_errors_have_sanitized_diagnostics_and_no_cached_success(self):
        failures = [TimeoutError("private-test-key"),
                    urllib.error.URLError(TimeoutError("private-test-key")),
                    urllib.error.URLError("https://private-test-key.example"),
                    urllib.error.HTTPError("https://private-test-key.example", 429, "private-test-key", {}, None),
                    OSError("private-test-key")]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), patch("urllib.request.urlopen", side_effect=failure):
                with self.assertRaises((RuntimeError, TimeoutError)) as caught:
                    self.call()
                self.assertNotIn("private-test-key", str(caught.exception))
                if isinstance(caught.exception, TimeoutError):
                    self.assertIn("90 seconds", str(caught.exception))
                self.assertFalse((self.root / "mask_selection.json").exists())
                self.assertNotIn("private-test-key", (self.root / "mask_selection_error.json").read_text())

    def test_missing_credentials_is_saved_without_calling_api(self):
        with patch("urllib.request.urlopen") as api:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                self.call(config={})
        api.assert_not_called()
        self.assertTrue((self.root / "mask_selection_error.json").exists())
        self.assertFalse((self.root / "mask_selection.json").exists())

    def test_nonfinite_json_is_rejected_with_readable_diagnostics(self):
        cases = [io.BytesIO(b'{"choices": [], "bad": NaN}'),
                 response(envelope(dict(status="ok", mask_ids=[float("nan")], note="")))]
        for body in cases:
            with patch("urllib.request.urlopen", return_value=body):
                with self.assertRaisesRegex(ValueError, "invalid.*JSON"):
                    self.call()
            failed = json.loads((self.root / "mask_selection_error.json").read_text())
            self.assertEqual(failed["status"], "error")
            self.assertFalse((self.root / "mask_selection.json").exists())

    def test_echoed_secret_is_redacted_without_corrupting_numeric_ids(self):
        value = dict(selection(), note='Observed "1" shape')
        with patch("urllib.request.urlopen", return_value=response(envelope(value))):
            self.assertEqual(self.call(config={"OPENAI_API_KEY": '"1"'}), [1, 7])
        saved = json.loads((self.root / "mask_selection.json").read_text())
        self.assertEqual(saved["response"]["mask_ids"], [1, 7])
        self.assertEqual(saved["response"]["note"], "Observed [REDACTED] shape")


if __name__ == "__main__":
    unittest.main()
