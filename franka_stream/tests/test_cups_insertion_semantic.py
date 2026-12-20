"""Offline tests for VLM functional pickup/insertion roles; no robot/API calls."""
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import numpy as np

from cups import insertion_semantic as semantic


def fixture(cup_count=1):
    points = [dict(id=index, world=world, pixel_rc=[3, 3 + index])
              for index, world in enumerate(([.20, -.2, .2], [.20, -.2, .1], [.20, -.2, .15]))]
    members = {"10": [0, 1, 2]}
    cups = []
    for index in range(cup_count):
        ids = []
        for delta in ([.04, 0], [0, .04], [-.04, 0], [0, -.04]):
            key = len(points)
            points.append(dict(id=key, world=[.35 + index * .12 + delta[0], .1 + delta[1], .10],
                               pixel_rc=[16 + delta[1] * 50, 15 + index * 8 + delta[0] * 50]))
            ids.append(key)
        members[str(20 + index)] = list(ids)
        cups.append(dict(mask_id=20 + index, mouth_keypoint_ids=list(ids),
                         floor_keypoint_ids=[ids[0]], weight=index + 1))
    proposal = dict(frame_id=100, candidates=points, mask_members=members)
    value = dict(status="ok", tube=dict(mask_id=10, grasp_keypoint_id=2,
                 axis_from_keypoint_id=0, axis_toward_tip_keypoint_id=1,
                 tip_keypoint_id=1, top_keypoint_id=0),
                 cups=cups, note="Measured roles")
    arrays = dict(rgb=np.zeros((32, 64, 3), dtype=np.uint8),
                  numbered_rgb=np.full((32, 64, 3), 30, dtype=np.uint8))
    return proposal, value, arrays


def response(value, **overrides):
    result = dict(model="gpt-6-astra-observed", choices=[dict(finish_reason="stop",
                  message=dict(content=json.dumps(value)))])
    result.update(overrides)
    return io.StringIO(json.dumps(result))


def plan_from_roles(value, *, pick_only=False):
    tube = value["tube"]
    pick = dict(type="pick", candidates=[dict(object=f"mask_{tube['mask_id']}", mask_id=tube["mask_id"],
                grasp=tube["grasp_keypoint_id"], tip=tube["tip_keypoint_id"], top=tube["top_keypoint_id"],
                axis_from=tube["axis_from_keypoint_id"], axis_toward=tube["axis_toward_tip_keypoint_id"], weight=1.)],
                approach=semantic.PICK_APPROACH.copy(),
                final=(semantic.PICK_ONLY_FINAL if pick_only else semantic.PICK_FINAL).copy(),
                completion=semantic.PICK_COMPLETION.copy())
    stages = [pick]
    if not pick_only:
        stages.append(dict(type="insert", held_object="selected_in_pick",
                          candidates=[dict(cup, object=f"mask_{cup['mask_id']}") for cup in value["cups"]],
                          approach=semantic.INSERT_APPROACH.copy(), final=semantic.INSERT_FINAL.copy(),
                          completion=semantic.INSERT_COMPLETION.copy()))
    return dict(status=value["status"], stages=stages, note=value["note"])


class ValidateInsertionRolesTest(unittest.TestCase):
    def test_one_cup_and_aligned_tracking_ownership(self):
        proposal, value, _ = fixture()
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertEqual(selected["tube"], value["tube"])
        self.assertEqual(selected["cups"][0]["object_name"], "cup_01")
        self.assertEqual(selected["cups"][0]["weight"], 1.)
        self.assertEqual(set(selected), {"tube", "cups", "ids", "mask_ids"})
        self.assertEqual(selected["ids"], [2, 0, 1, 3, 4, 5, 6])
        self.assertEqual(selected["mask_ids"], [10, 10, 10, 20, 20, 20, 20])
        self.assertNotIn(selected["tube"]["mask_id"], [cup["mask_id"] for cup in selected["cups"]])

    def test_many_cups_image_order_and_normalized_weights(self):
        for count in (2, 3, 5):
            with self.subTest(count=count):
                proposal, value, _ = fixture(count)
                value["cups"].reverse()
                selected = semantic.validate_geometry_roles(value, proposal)
                self.assertEqual([cup["mask_id"] for cup in selected["cups"]], list(range(20, 20 + count)))
                self.assertEqual([cup["object_name"] for cup in selected["cups"]],
                                 [f"cup_{i:02d}" for i in range(1, count + 1)])
                self.assertAlmostEqual(sum(cup["weight"] for cup in selected["cups"]), 1.)
                self.assertEqual(len(selected["ids"]), len(set(selected["ids"])))

    def test_grasp_can_reuse_axis_anchor(self):
        proposal, value, _ = fixture()
        value["tube"]["grasp_keypoint_id"] = 0
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertEqual(selected["ids"][:2], [0, 1])
        self.assertEqual(len(selected["ids"]), 6)

    def test_unselected_tube_ends_remain_null_for_explicit_runtime_fallback(self):
        proposal, value, _ = fixture()
        value["tube"]["tip_keypoint_id"] = None
        value["tube"]["top_keypoint_id"] = None
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertIsNone(selected["tube"]["tip_keypoint_id"])
        self.assertIsNone(selected["tube"]["top_keypoint_id"])
        self.assertEqual(selected["cups"][0]["floor_keypoint_ids"], [3])
        self.assertNotIn(None, selected["ids"])

    def test_visible_endpoints_and_interior_floor_are_tracked_with_their_owners(self):
        proposal, value, _ = fixture()
        tip, top, floor = len(proposal["candidates"]), len(proposal["candidates"]) + 1, len(proposal["candidates"]) + 2
        proposal["candidates"].extend([
            dict(id=tip, world=[.20, -.2, .09], pixel_rc=[5, 3]),
            dict(id=top, world=[.20, -.2, .21], pixel_rc=[1, 3]),
            dict(id=floor, world=[.35, .1, .02], pixel_rc=[16, 15])])
        proposal["mask_members"]["10"].extend([tip, top])
        proposal["mask_members"]["20"].append(floor)
        value["tube"].update(tip_keypoint_id=tip, top_keypoint_id=top)
        value["cups"][0]["floor_keypoint_ids"] = [floor]
        selected = semantic.validate_geometry_roles(value, proposal)
        owners = dict(zip(selected["ids"], selected["mask_ids"]))
        self.assertEqual([owners[key] for key in (tip, top, floor)], [10, 10, 20])
        self.assertEqual(selected["ids"][:5], [2, 0, 1, tip, top])

    def test_physical_ends_reject_wrong_owner_and_same_end(self):
        proposal, valid, _ = fixture()
        for changes in (dict(tip_keypoint_id=3), dict(top_keypoint_id=900),
                        dict(tip_keypoint_id=True), dict(tip_keypoint_id=0)):
            value = copy.deepcopy(valid)
            value["tube"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)

    def test_cup_functional_points_still_require_owned_nonempty_id_lists(self):
        proposal, valid, _ = fixture()
        for role in ("mouth_keypoint_ids", "floor_keypoint_ids"):
            for keys in (None, [], [0], [True], [900], [3, 3]):
                value = copy.deepcopy(valid)
                value["cups"][0][role] = keys
                with self.subTest(role=role, keys=keys), self.assertRaises(ValueError):
                    semantic.validate_geometry_roles(value, proposal)

    def test_single_point_can_bind_both_mouth_and_floor_and_is_tracked_once(self):
        proposal, value, _ = fixture()
        value["cups"][0].update(mouth_keypoint_ids=[3], floor_keypoint_ids=[3])
        result = semantic.validate_geometry_roles(value, proposal)
        self.assertEqual(result["cups"][0]["mouth_keypoint_ids"], [3])
        self.assertEqual(result["cups"][0]["floor_keypoint_ids"], [3])
        self.assertEqual(result["ids"], [2, 0, 1, 3])
        self.assertEqual(result["mask_ids"], [10, 10, 10, 20])

    def test_multiple_reference_points_preserve_arithmetic_mean_inputs_and_shared_ids(self):
        proposal, value, _ = fixture()
        value["cups"][0].update(mouth_keypoint_ids=[3, 4], floor_keypoint_ids=[4, 5])
        result = semantic.validate_geometry_roles(value, proposal)
        selected = result["cups"][0]
        self.assertEqual(selected["mouth_keypoint_ids"], [3, 4])
        self.assertEqual(selected["floor_keypoint_ids"], [4, 5])
        self.assertEqual(result["ids"], [2, 0, 1, 3, 4, 5])
        by_id = {point["id"]: point["world"] for point in proposal["candidates"]}
        np.testing.assert_allclose(np.mean([by_id[key] for key in selected["mouth_keypoint_ids"]], axis=0),
                                   [.37, .12, .1])
        np.testing.assert_allclose(np.mean([by_id[key] for key in selected["floor_keypoint_ids"]], axis=0),
                                   [.33, .12, .1])

    def test_missing_objects_and_insufficient_evidence(self):
        proposal, valid, _ = fixture()
        for changes in (dict(tube=None), dict(cups=[]),
                        dict(status="insufficient_evidence", tube=None, cups=[], note="No tube")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(dict(valid, **changes), proposal)

    def test_unknown_point_mask_and_wrong_owner(self):
        proposal, valid, _ = fixture()
        for field, replacement in (("mask_id", 900), ("grasp_keypoint_id", 900),
                                   ("grasp_keypoint_id", 3), ("grasp_keypoint_id", True)):
            value = copy.deepcopy(valid)
            value["tube"][field] = replacement
            with self.subTest(field=field, replacement=replacement), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)

    def test_objects_cannot_share_masks_or_functional_roles(self):
        proposal, valid, _ = fixture(2)
        invalid = []
        value = copy.deepcopy(valid)
        value["cups"][0]["mask_id"] = 10
        invalid.append(value)
        value = copy.deepcopy(valid)
        value["cups"][1]["mask_id"] = 20
        invalid.append(value)
        value = copy.deepcopy(valid)
        value["cups"][1]["mouth_keypoint_ids"] = [3, 7, 8]
        invalid.append(value)
        value = copy.deepcopy(valid)
        value["cups"][0]["mouth_keypoint_ids"] = [0, 3, 4]
        invalid.append(value)
        value = copy.deepcopy(valid)
        value["cups"][0]["mouth_keypoint_ids"] = [3, 3, 4]
        invalid.append(value)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)

    def test_selected_mask_cannot_encompass_other_selected_object(self):
        proposal, value, _ = fixture()
        proposal["mask_members"]["20"].append(0)
        with self.assertRaisesRegex(ValueError, "another object's"):
            semantic.validate_geometry_roles(value, proposal)

    def test_axis_geometry_is_measured_and_non_degenerate(self):
        for world in ([.20000001, -.2, .2], [np.nan, -.2, .1], [np.inf, -.2, .1], [.3, -.2]):
            proposal, value, _ = fixture()
            proposal["candidates"][1]["world"] = world
            with self.subTest(world=world), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)
        proposal, value, _ = fixture()
        value["tube"]["axis_toward_tip_keypoint_id"] = 0
        with self.assertRaisesRegex(ValueError, "axis anchors"):
            semantic.validate_geometry_roles(value, proposal)

    def test_short_nonzero_tube_axis_has_no_four_centimeter_gate(self):
        proposal, value, _ = fixture()
        proposal["candidates"][1]["world"] = [.201, -.2, .2]
        self.assertEqual(semantic.validate_geometry_roles(value, proposal)["tube"], value["tube"])

    def test_functional_cup_estimates_do_not_require_circle_horizontal_size_or_coverage(self):
        for variant in ("collinear", "tilted", "tiny", "huge", "one_point", "two_points"):
            proposal, value, _ = fixture()
            for index, point in enumerate(proposal["candidates"][3:7]):
                if variant == "collinear":
                    point["world"] = [.30 + .01 * index, .1, .1]
                elif variant == "tilted":
                    point["world"][2] += .03 * index
                elif variant in ("tiny", "huge"):
                    scale = .001 if variant == "tiny" else 100.
                    point["world"][:2] = (scale * (np.asarray(point["world"][:2]) - [.35, .1]) + [.35, .1]).tolist()
            if variant in ("one_point", "two_points"):
                value["cups"][0]["mouth_keypoint_ids"] = [3] if variant == "one_point" else [3, 4]
            with self.subTest(variant=variant):
                result = semantic.validate_geometry_roles(value, proposal)
                self.assertEqual(result["cups"][0]["mouth_keypoint_ids"], value["cups"][0]["mouth_keypoint_ids"])

    def test_reported_41_mm_front_rear_height_difference_does_not_reject_estimate(self):
        proposal, value, _ = fixture()
        proposal["candidates"][3]["world"][2] = .021
        proposal["candidates"][4]["world"][2] = .062
        value["cups"][0].update(mouth_keypoint_ids=[3, 4], floor_keypoint_ids=[4])
        result = semantic.compile_plan(plan_from_roles(value), proposal)
        self.assertEqual(result["stages"], ["pick", "insert"])
        self.assertEqual(result["cups"][0]["mouth_keypoint_ids"], [3, 4])
        self.assertEqual(result["cups"][0]["floor_keypoint_ids"], [4])

    def test_floor_estimate_need_not_be_below_or_inside_mouth(self):
        for world in ([.35, .1, .3], [.95, .1, .02], [.35, .1, .1]):
            proposal, value, _ = fixture()
            proposal["candidates"][6]["world"] = world
            value["cups"][0].update(mouth_keypoint_ids=[3], floor_keypoint_ids=[6])
            with self.subTest(world=world):
                result = semantic.validate_geometry_roles(value, proposal)
                self.assertEqual(result["cups"][0]["floor_keypoint_ids"], [6])

    def test_cup_estimate_still_requires_finite_three_dimensional_coordinates(self):
        for world in ([np.nan, .1, .1], [.35, np.inf, .1], [.35, .1]):
            proposal, value, _ = fixture()
            proposal["candidates"][3]["world"] = world
            with self.subTest(world=world), self.assertRaisesRegex(ValueError, "finite 3D"):
                semantic.validate_geometry_roles(value, proposal)

    def test_invalid_weights_and_duplicate_proposal_ids(self):
        for weight in (0, -1, True, np.inf, np.nan):
            proposal, value, _ = fixture()
            value["cups"][0]["weight"] = weight
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)
        proposal, value, _ = fixture()
        proposal["candidates"].append(proposal["candidates"][0])
        with self.assertRaisesRegex(ValueError, "distinct integers"):
            semantic.validate_geometry_roles(value, proposal)


class CompilePlanTest(unittest.TestCase):
    def test_pick_only_compiles_without_cups_or_insertion_roles(self):
        proposal, roles, _ = fixture(0)
        plan = plan_from_roles(roles, pick_only=True)
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual(result["stages"], ["pick"])
        self.assertEqual(result["cups"], [])
        self.assertEqual(result["ids"], [2, 0, 1])
        self.assertEqual(result["mask_ids"], [10, 10, 10])
        self.assertEqual(result["plan"], plan)

    def test_pick_insert_preserves_model_roles_and_positive_soft_priors(self):
        proposal, roles, _ = fixture(3)
        plan = plan_from_roles(roles)
        plan["stages"][1]["candidates"].reverse()
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual(result["stages"], ["pick", "insert"])
        self.assertEqual(result["tube"], roles["tube"])
        self.assertEqual([cup["object_name"] for cup in result["cups"]], ["cup_01", "cup_02", "cup_03"])
        self.assertAlmostEqual(result["cups"][2]["weight"], .5)
        by_mask = {cup["mask_id"]: cup["weight"] for cup in result["cups"]}
        for cup in result["plan"]["stages"][1]["candidates"]:
            self.assertEqual(cup["weight"], by_mask[cup["mask_id"]])
        self.assertEqual(plan["stages"][1]["candidates"][0]["weight"], 3)  # Caller evidence is not mutated.

    def test_stage_order_is_bounded_and_cannot_skip_pick(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        for stages in ([], list(reversed(base["stages"])), base["stages"] * 2,
                       [base["stages"][1]], [dict(type="pour")]):
            with self.subTest(stages=stages), self.assertRaisesRegex(ValueError, "stage"):
                semantic.compile_plan(dict(base, stages=stages), proposal)

    def test_held_object_must_follow_actual_pick(self):
        proposal, roles, _ = fixture()
        plan = plan_from_roles(roles)
        plan["stages"][1]["held_object"] = "mask_20"
        with self.assertRaisesRegex(ValueError, "selected_in_pick"):
            semantic.compile_plan(plan, proposal)

    def test_unsupported_actions_rejected_in_every_action_field(self):
        proposal, roles, _ = fixture()
        for index, field, extra in ((0, "approach", "hold_lb"), (0, "final", "open_after_empty_grasp"),
                                    (0, "completion", "both_fingers_contact_confirmed"),
                                    (1, "approach", "lift_from_rack"), (1, "final", "press_a_again"),
                                    (1, "completion", "release_tube")):
            plan = plan_from_roles(roles)
            plan["stages"][index][field].append(extra)
            with self.subTest(index=index, field=field), self.assertRaisesRegex(ValueError, "bounded action"):
                semantic.compile_plan(plan, proposal)

    def test_object_identity_and_candidate_count_checked(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        wrong = copy.deepcopy(base)
        wrong["stages"][0]["candidates"][0]["object"] = "mask_20"
        extra = copy.deepcopy(base)
        extra["stages"][0]["candidates"] *= 2
        no_cups = copy.deepcopy(base)
        no_cups["stages"][1]["candidates"] = []
        zero_prior = copy.deepcopy(base)
        zero_prior["stages"][0]["candidates"][0]["weight"] = 0
        for plan in (wrong, extra, no_cups, zero_prior):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                semantic.compile_plan(plan, proposal)

    def test_unknown_fields_and_insufficient_evidence_are_not_execution_plans(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        for plan in (dict(base, execute_code="robot.move()"),
                     dict(status="insufficient_evidence", stages=[], note="No tube")):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                semantic.compile_plan(plan, proposal)


class SelectInsertionRolesTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.directory.cleanup)
        self.proposal, roles, self.arrays = fixture(2)
        self.value = plan_from_roles(roles)
        self.config = {"OPENAI_API_KEY": "do-not-log-test-secret", "CUPS_MODEL": "gpt-6-astra"}

    def select(self, config=None, task=None):
        return semantic.select_insertion_roles(self.proposal, self.arrays, self.directory.name,
                                               self.config if config is None else config, task)

    def test_api_request_logs_roles_actual_model_and_timing(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)) as call:
            result = self.select()
        req = call.call_args.args[0]
        self.assertEqual(call.call_args.kwargs["timeout"], 90)
        sent = json.loads(req.data)
        self.assertEqual(sent["model"], "gpt-6-astra")
        self.assertEqual(sent["reasoning_effort"], "low")
        self.assertTrue(sent["response_format"]["json_schema"]["strict"])
        content = sent["messages"][0]["content"]
        self.assertEqual(len(content), 3)
        self.assertEqual(json.loads(content[0]["text"])["task"], semantic.TASK)
        self.assertEqual(json.loads(content[0]["text"])["candidates"], self.proposal["candidates"])
        record = json.loads((Path(self.directory.name) / "insertion_semantics.json").read_text())
        self.assertEqual(record["selections"], result)
        self.assertEqual(record["model"], "gpt-6-astra-observed")
        self.assertEqual(record["requested_model"], "gpt-6-astra")
        self.assertEqual(record["frame_id"], 100)
        self.assertGreaterEqual(record["duration_seconds"], 0)
        self.assertEqual(record["selection_policy"]["grasp_target"], "tube")
        self.assertEqual(record["selection_policy"]["insertion_reference"],
                         "estimated_tip_at_estimated_cup_floor_plus_0.022_m")
        self.assertEqual(record["selection_policy"]["version"], 5)
        self.assertEqual(record["selection_policy"]["cup_landmark_semantics"],
                         "functional_landmark_estimate_not_certified")
        self.assertEqual(record["cup_landmark_semantics"], "functional_landmark_estimate_not_certified")
        self.assertEqual(record["stages"], ["pick", "insert"])
        self.assertEqual(record["compiled_plan"], result["plan"])
        self.assertEqual(json.loads(content[0]["text"])["objects"]["mask_10"]["mask_id"], 10)
        for path in Path(self.directory.name).glob("*.json"):
            self.assertNotIn(self.config["OPENAI_API_KEY"], path.read_text())

    def test_exact_cache_needs_no_api_or_secret(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)) as call:
            expected = self.select()
            self.assertEqual(self.select({}), expected)
            self.assertEqual(call.call_count, 1)

    def test_structured_schema_exposes_nonempty_functional_reference_lists(self):
        schema = semantic._schema()
        insert = schema["properties"]["stages"]["items"]["anyOf"][1]
        fields = insert["properties"]["candidates"]["items"]["properties"]
        for name in ("mouth_keypoint_ids", "floor_keypoint_ids"):
            self.assertEqual(fields[name]["type"], "array")
            self.assertEqual(fields[name]["minItems"], 1)
        self.assertNotIn("opening_keypoint_ids", fields)
        self.assertNotIn("floor_keypoint_id", fields)

    def test_previous_strict_geometry_policy_cache_is_rejected_without_api(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)):
            self.select()
        path = Path(self.directory.name)/"insertion_semantics.json"
        record = json.loads(path.read_text())
        record["selection_policy"]["version"] = 4
        path.write_text(json.dumps(record))
        with patch.object(semantic.urllib.request, "urlopen") as call, \
                self.assertRaisesRegex(ValueError, "initial insertion task or evidence"):
            self.select()
        call.assert_not_called()

    def test_natural_task_and_returned_model_stages_are_used(self):
        for task, pick_only in (("拿起黑色管子并保持，不插杯子", True),
                                ("抓住黑色管子，插入合适的杯子", False)):
            proposal, roles, arrays = fixture(0 if pick_only else 2)
            value = plan_from_roles(roles, pick_only=pick_only)
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory, \
                    patch.object(semantic.urllib.request, "urlopen", return_value=response(value)) as call:
                result = semantic.select_insertion_roles(proposal, arrays, directory, self.config, task)
                sent = json.loads(call.call_args.args[0].data)
                self.assertEqual(json.loads(sent["messages"][0]["content"][0]["text"])["task"], task)
                self.assertEqual(result["stages"], [stage["type"] for stage in value["stages"]])
                self.assertEqual(result["cups"] == [], pick_only)
                self.assertEqual(call.call_count, 1)
                cached = semantic.select_insertion_roles(proposal, arrays, directory, {}, task)
                self.assertEqual(cached, result)
                self.assertEqual(call.call_count, 1)
                with self.assertRaisesRegex(ValueError, "initial insertion task or evidence"):
                    semantic.select_insertion_roles(proposal, arrays, directory, self.config, task + "，改任务")

    def test_empty_task_is_rejected_without_model_call(self):
        with patch.object(semantic.urllib.request, "urlopen") as call, \
                self.assertRaisesRegex(ValueError, "nonempty text"):
            self.select(task="  ")
        call.assert_not_called()

    def test_cache_binds_frame_proposal_both_images_and_instruction(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)):
            self.select()
        cases = ("frame", "point", "rgb", "numbered_rgb", "instruction", "task")
        for case in cases:
            proposal, arrays = copy.deepcopy(self.proposal), {k: v.copy() for k, v in self.arrays.items()}
            if case == "frame":
                proposal["frame_id"] += 1
            elif case == "point":
                proposal["candidates"][0]["world"][0] += .001
            elif case in arrays:
                arrays[case][0, 0, 0] += 1
            patch_name = "INSTRUCTION" if case == "instruction" else "TASK"
            replacement = "different" if case in ("instruction", "task") else getattr(semantic, patch_name)
            with self.subTest(case=case), patch.object(semantic, patch_name, replacement), \
                    patch.object(semantic.urllib.request, "urlopen") as call, \
                    self.assertRaisesRegex(ValueError, "initial insertion task or evidence"):
                semantic.select_insertion_roles(proposal, arrays, self.directory.name, self.config)
            call.assert_not_called()

    def test_no_key_stops_before_api(self):
        with patch.object(semantic.urllib.request, "urlopen") as call, \
                self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            self.select({})
        call.assert_not_called()

    def test_failure_or_refusal_never_creates_accepted_cache(self):
        errors = (
            urllib.error.HTTPError("https://example.invalid", 429, "rate limit", {}, None),
            TimeoutError("timed out"),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__), \
                    patch.object(semantic.urllib.request, "urlopen", side_effect=error), \
                    self.assertRaises((RuntimeError, TimeoutError)):
                self.select()
            self.assertFalse((Path(self.directory.name) / "insertion_semantics.json").exists())
        for choice in (dict(message=dict(refusal="Cannot select")),
                       dict(finish_reason="length", message=dict(content="{}")),
                       dict(message=dict(content="not json")),
                       dict(message=dict(content='{"weight": NaN}')),
                       dict(message=dict(content='{"status":"ok", "status":"insufficient_evidence"}'))):
            with self.subTest(choice=choice), patch.object(semantic.urllib.request, "urlopen",
                    return_value=response(self.value, choices=[choice])), self.assertRaises(ValueError):
                self.select()
            self.assertFalse((Path(self.directory.name) / "insertion_semantics.json").exists())
        failure = json.loads((Path(self.directory.name) / "insertion_semantic_failure.json").read_text())
        self.assertEqual(failure["status"], "error")
        self.assertGreaterEqual(failure["duration_seconds"], 0)

    def test_invalid_api_roles_stop_initialization_and_record_evidence(self):
        self.value["stages"][0]["candidates"][0]["grasp"] = 3
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)), \
                self.assertRaisesRegex(ValueError, "ownership"):
            self.select()
        failure = json.loads((Path(self.directory.name) / "insertion_semantic_failure.json").read_text())
        self.assertEqual(failure["response"], self.value)
        self.assertEqual(failure["frame_id"], 100)
        self.assertFalse((Path(self.directory.name) / "insertion_semantics.json").exists())


if __name__ == "__main__":
    unittest.main()
