"""Offline tests for the VLM task plan and its keypoint roles; no robot/API calls."""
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
        cups.append(dict(mask_id=20 + index, mouth_keypoint_ids=list(ids), weight=index + 1))
    proposal = dict(frame_id=100, candidates=points, mask_members=members)
    value = dict(status="ok", tubes=[dict(mask_id=10, weight=1., grasp_keypoint_id=2,
                 axis_from_keypoint_id=0, axis_toward_tip_keypoint_id=1,
                 tip_keypoint_id=1, top_keypoint_id=0)],
                 cups=cups, note="Measured roles")
    arrays = dict(rgb=np.zeros((32, 64, 3), dtype=np.uint8),
                  numbered_rgb=np.full((32, 64, 3), 30, dtype=np.uint8))
    return proposal, value, arrays


def add_tube(proposal, value, *, mask=11, column=40, weight=1.):
    """A second tube to the right of the first one in the image."""
    first = len(proposal["candidates"])
    proposal["candidates"] += [dict(id=first + index, world=[.30, -.2, z], pixel_rc=[3, column + index])
                               for index, z in enumerate((.2, .1, .15))]
    proposal["mask_members"][str(mask)] = [first, first + 1, first + 2]
    value["tubes"].append(dict(mask_id=mask, weight=weight, grasp_keypoint_id=first + 2,
                               axis_from_keypoint_id=first, axis_toward_tip_keypoint_id=first + 1,
                               tip_keypoint_id=first + 1, top_keypoint_id=first))


def response(value, **overrides):
    result = dict(model="gpt-6-astra-observed", choices=[dict(finish_reason="stop",
                  message=dict(content=json.dumps(value)))])
    result.update(overrides)
    return io.StringIO(json.dumps(result))


def plan_from_roles(value, *, pick_only=False):
    """The model's answer that names the same keypoints."""
    subtasks = [dict(type="grasp", candidates=[dict(
        object=tube["mask_id"], weight=tube["weight"], grasp_point=tube["grasp_keypoint_id"],
        moving_point=None if pick_only else tube["tip_keypoint_id"],
        up_axis=[tube["axis_toward_tip_keypoint_id"], tube["axis_from_keypoint_id"]], front_axis=None)
        for tube in value["tubes"]])]
    if not pick_only:
        subtasks.append(dict(type="interact", goal_point="inside", goal_axis="upright", candidates=[
            dict(object=cup["mask_id"], weight=cup["weight"], target_points=list(cup["mouth_keypoint_ids"]))
            for cup in value["cups"]]))
    return dict(status=value["status"], subtasks=subtasks, note=value["note"])


class ValidateInsertionRolesTest(unittest.TestCase):
    def test_one_cup_and_aligned_tracking_ownership(self):
        proposal, value, _ = fixture()
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertEqual(selected["tubes"], [dict(value["tubes"][0], object_name="tube_01")])
        self.assertEqual(selected["cups"][0]["object_name"], "cup_01")
        self.assertEqual(selected["cups"][0]["weight"], 1.)
        self.assertEqual(set(selected), {"tubes", "cups", "ids", "mask_ids"})
        self.assertEqual(selected["ids"], [2, 0, 1, 3, 4, 5, 6])
        self.assertEqual(selected["mask_ids"], [10, 10, 10, 20, 20, 20, 20])
        self.assertNotIn(selected["tubes"][0]["mask_id"], [cup["mask_id"] for cup in selected["cups"]])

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
        value["tubes"][0]["grasp_keypoint_id"] = 0
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertEqual(selected["ids"][:2], [0, 1])
        self.assertEqual(len(selected["ids"]), 6)

    def test_unselected_tube_ends_remain_null_for_explicit_runtime_fallback(self):
        proposal, value, _ = fixture()
        value["tubes"][0]["tip_keypoint_id"] = None
        value["tubes"][0]["top_keypoint_id"] = None
        selected = semantic.validate_geometry_roles(value, proposal)
        self.assertIsNone(selected["tubes"][0]["tip_keypoint_id"])
        self.assertIsNone(selected["tubes"][0]["top_keypoint_id"])
        self.assertNotIn(None, selected["ids"])

    def test_visible_endpoints_are_tracked_with_their_owner(self):
        proposal, value, _ = fixture()
        tip, top = len(proposal["candidates"]), len(proposal["candidates"]) + 1
        proposal["candidates"].extend([
            dict(id=tip, world=[.20, -.2, .09], pixel_rc=[5, 3]),
            dict(id=top, world=[.20, -.2, .21], pixel_rc=[1, 3])])
        proposal["mask_members"]["10"].extend([tip, top])
        value["tubes"][0].update(tip_keypoint_id=tip, top_keypoint_id=top)
        selected = semantic.validate_geometry_roles(value, proposal)
        owners = dict(zip(selected["ids"], selected["mask_ids"]))
        self.assertEqual([owners[key] for key in (tip, top)], [10, 10])
        self.assertEqual(selected["ids"][:5], [2, 0, 1, tip, top])

    def test_physical_ends_reject_wrong_owner_and_same_end(self):
        proposal, valid, _ = fixture()
        for changes in (dict(tip_keypoint_id=3), dict(top_keypoint_id=900),
                        dict(tip_keypoint_id=True), dict(tip_keypoint_id=0)):
            value = copy.deepcopy(valid)
            value["tubes"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)

    def test_target_points_require_owned_nonempty_id_lists(self):
        proposal, valid, _ = fixture()
        for keys in (None, [], [0], [True], [900], [3, 3]):
            value = copy.deepcopy(valid)
            value["cups"][0]["mouth_keypoint_ids"] = keys
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(value, proposal)

    def test_missing_objects_and_insufficient_evidence(self):
        proposal, valid, _ = fixture()
        for changes in (dict(tubes=None), dict(tubes=[]), dict(cups=[]),
                        dict(status="insufficient_evidence", tubes=[], cups=[], note="No tube")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                semantic.validate_geometry_roles(dict(valid, **changes), proposal)

    def test_unknown_point_mask_and_wrong_owner(self):
        proposal, valid, _ = fixture()
        for field, replacement in (("mask_id", 900), ("grasp_keypoint_id", 900),
                                   ("grasp_keypoint_id", 3), ("grasp_keypoint_id", True)):
            value = copy.deepcopy(valid)
            value["tubes"][0][field] = replacement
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
        value["tubes"][0]["axis_toward_tip_keypoint_id"] = 0
        with self.assertRaisesRegex(ValueError, "axis anchors"):
            semantic.validate_geometry_roles(value, proposal)

    def test_short_nonzero_tube_axis_has_no_four_centimeter_gate(self):
        proposal, value, _ = fixture()
        proposal["candidates"][1]["world"] = [.201, -.2, .2]
        self.assertEqual(semantic.validate_geometry_roles(value, proposal)["tubes"],
                         [dict(value["tubes"][0], object_name="tube_01")])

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
    def test_grasp_only_needs_no_target(self):
        proposal, roles, _ = fixture(0)
        plan = plan_from_roles(roles, pick_only=True)
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual(result["stages"], ["pick"])
        self.assertEqual(result["cups"], [])
        self.assertEqual(result["ids"], [2, 0, 1])
        self.assertEqual(result["mask_ids"], [10, 10, 10])
        self.assertIsNone(result["tubes"][0]["tip_keypoint_id"])
        self.assertEqual(result["plan"], plan)

    def test_answer_binds_the_roles_that_the_controllers_read(self):
        proposal, roles, _ = fixture(3)
        plan = plan_from_roles(roles)
        plan["subtasks"][1]["candidates"].reverse()
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual(result["stages"], ["pick", "insert"])
        self.assertEqual(result["tubes"], [dict(roles["tubes"][0], object_name="tube_01")])
        self.assertEqual([cup["object_name"] for cup in result["cups"]], ["cup_01", "cup_02", "cup_03"])
        self.assertAlmostEqual(result["cups"][2]["weight"], .5)
        by_mask = {cup["mask_id"]: cup["weight"] for cup in result["cups"]}
        for target in result["plan"]["subtasks"][1]["candidates"]:
            self.assertAlmostEqual(target["weight"], by_mask[target["object"]])
        self.assertEqual(plan["subtasks"][1]["candidates"][0]["weight"], 3)  # Caller evidence is not mutated.

    def test_valid_plans_beyond_this_robot_are_named_not_executed(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        level = copy.deepcopy(base)
        level["subtasks"][1]["goal_point"] = "above"
        place = copy.deepcopy(base)
        place["subtasks"][1]["goal_point"] = "on"
        longer = copy.deepcopy(base)
        longer["subtasks"].append(copy.deepcopy(base["subtasks"][1]))
        for plan, reason in ((level, r"goal above \+ upright"), (place, r"goal on \+ upright"),
                             (longer, "grasp -> interact -> interact")):
            with self.subTest(reason=reason), \
                    self.assertRaisesRegex(ValueError, "cannot execute it yet: .*" + reason):
                semantic.compile_plan(plan, proposal)

    def test_pouring_binds_the_spout_and_the_point_behind_it(self):
        proposal, roles, _ = fixture(2)
        plan = plan_from_roles(roles)
        plan["subtasks"][1].update(goal_point="above", goal_axis="tilted")
        vessel = plan["subtasks"][0]["candidates"][0]
        with self.assertRaisesRegex(ValueError, "needs a front_axis"):
            semantic.compile_plan(plan, proposal)
        # The spout may also be the upper point of up_axis.
        vessel.update(grasp_point=2, moving_point=0, up_axis=[1, 0], front_axis=[2, 0])
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual(result["stages"], ["pick", "pour"])
        tube, = result["tubes"]
        self.assertEqual((tube["object_name"], tube["tip_keypoint_id"], tube["back_keypoint_id"]), ("vessel_01", 0, 2))
        self.assertEqual(result["ids"][:3], [2, 0, 1])
        self.assertEqual([cup["object_name"] for cup in result["cups"]], ["cup_01", "cup_02"])
        for front, reason in (([3, 0], "ownership"), ([0, 2], "behind it")):
            vessel["front_axis"] = front
            with self.subTest(front=front), self.assertRaisesRegex(ValueError, reason):
                semantic.compile_plan(plan, proposal)

    def test_every_object_that_fits_the_task_stays_a_candidate_to_grasp(self):
        proposal, roles, _ = fixture(2)
        add_tube(proposal, roles, weight=3.)
        plan = plan_from_roles(roles)
        plan["subtasks"][0]["candidates"].reverse()
        result = semantic.compile_plan(plan, proposal)
        self.assertEqual([(tube["object_name"], tube["mask_id"], tube["weight"]) for tube in result["tubes"]],
                         [("tube_01", 10, .25), ("tube_02", 11, .75)])
        self.assertEqual(result["ids"], [2, 0, 1, 13, 11, 12, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(result["mask_ids"], [10] * 3 + [11] * 3 + [20] * 4 + [21] * 4)
        self.assertEqual(result["stages"], ["pick", "insert"])

    def test_candidates_to_grasp_cannot_be_one_object_twice_or_borrow_points(self):
        proposal, roles, _ = fixture()
        add_tube(proposal, roles)
        twice, borrowed, no_tip = (plan_from_roles(roles) for _ in range(3))
        twice["subtasks"][0]["candidates"][1] = copy.deepcopy(twice["subtasks"][0]["candidates"][0])
        borrowed["subtasks"][0]["candidates"][1]["grasp_point"] = 2
        no_tip["subtasks"][0]["candidates"][1]["moving_point"] = None
        for plan, reason in ((twice, "distinct"), (borrowed, "ownership"), (no_tip, "needs a moving_point")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                semantic.compile_plan(plan, proposal)

    def test_an_object_must_be_grasped_before_it_interacts(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        for subtasks, reason in (([], "subtask list"), ([base["subtasks"][1]], "grasped in an earlier"),
                                 ([dict(type="pour")], "Unknown subtask type")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                semantic.compile_plan(dict(base, subtasks=subtasks), proposal)

    def test_held_object_needs_a_lower_moving_point_and_a_real_axis(self):
        proposal, roles, _ = fixture()
        for changes, reason in ((dict(moving_point=None), "needs a moving_point"),
                                (dict(moving_point=0), "lower end"),
                                (dict(moving_point=3), "ownership"),
                                (dict(up_axis=[1]), "two distinct"), (dict(up_axis=[1, 1]), "two distinct"),
                                (dict(up_axis=None), "two distinct"), (dict(front_axis=[0, 3]), "ownership"),
                                (dict(grasp_point=3), "ownership")):
            plan = plan_from_roles(roles)
            plan["subtasks"][0]["candidates"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                semantic.compile_plan(plan, proposal)

    def test_malformed_answers_are_not_execution_plans(self):
        proposal, roles, _ = fixture()
        base = plan_from_roles(roles)
        no_target, zero, extra, goal = (copy.deepcopy(base) for _ in range(4))
        no_target["subtasks"][1]["candidates"] = []
        zero["subtasks"][0]["candidates"][0]["weight"] = 0
        extra["subtasks"][1]["candidates"][0]["coordinates"] = [0, 0, 0]
        goal["subtasks"][1]["goal_point"] = "beside"
        for plan in (no_target, zero, extra, goal, dict(base, execute_code="robot.move()"),
                     dict(status="insufficient_evidence", subtasks=[], note="No pen")):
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
        self.assertEqual([item["type"] for item in content], ["text", "text", "image_url", "image_url"])
        self.assertTrue(content[0]["text"].endswith(f'Task: "{semantic.TASK}"\n'))
        self.assertNotIn("{instruction}", content[0]["text"])
        scene = json.loads(content[1]["text"].split("\n", 1)[1])
        self.assertEqual([(p["id"], p["position_m"]) for p in scene["keypoints"]],
                         [(p["id"], p["world"]) for p in self.proposal["candidates"]])
        self.assertEqual({o["object"]: o["keypoints"] for o in scene["objects"]},
                         {int(mask): keys for mask, keys in self.proposal["mask_members"].items()})
        record = json.loads((Path(self.directory.name) / "insertion_semantics.json").read_text())
        self.assertEqual(record["selections"], result)
        self.assertEqual(record["model"], "gpt-6-astra-observed")
        self.assertEqual(record["requested_model"], "gpt-6-astra")
        self.assertEqual(record["frame_id"], 100)
        self.assertGreaterEqual(record["duration_seconds"], 0)
        self.assertEqual(record["selection_policy"]["version"], 6)
        self.assertEqual(record["stages"], ["pick", "insert"])
        self.assertEqual(record["compiled_plan"], result["plan"])
        for path in Path(self.directory.name).glob("*.json"):
            self.assertNotIn(self.config["OPENAI_API_KEY"], path.read_text())

    def test_exact_cache_needs_no_api_or_secret(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)) as call:
            expected = self.select()
            self.assertEqual(self.select({}), expected)
            self.assertEqual(call.call_count, 1)

    def test_enforced_schema_has_the_fields_that_the_prompt_describes(self):
        grasp, interact = semantic._schema()["properties"]["subtasks"]["items"]["anyOf"]
        for subtask, fields in ((grasp, semantic.GRASP_FIELDS), (interact, semantic.TARGET_FIELDS)):
            candidate = subtask["properties"]["candidates"]["items"]
            self.assertEqual(set(candidate["properties"]), fields)
            self.assertEqual(set(candidate["required"]), fields)
            for name in fields:
                self.assertIn(f'"{name}"', semantic.INSTRUCTION)
        self.assertEqual(set(interact["required"]), {"type", "goal_point", "goal_axis", "candidates"})

    def test_prompt_names_no_object_of_the_experiment(self):
        text = semantic.INSTRUCTION.lower()
        for word in ("tube", "black", "stem", "flower", "vase", "insert"):
            self.assertNotIn(word, text)

    def test_previous_strict_geometry_policy_cache_is_rejected_without_api(self):
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)):
            self.select()
        path = Path(self.directory.name)/"insertion_semantics.json"
        record = json.loads(path.read_text())
        record["selection_policy"]["version"] = 5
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
                self.assertIn(f'Task: "{task}"', sent["messages"][0]["content"][0]["text"])
                self.assertEqual(result["stages"], ["pick"] if pick_only else ["pick", "insert"])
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
        self.value["subtasks"][0]["candidates"][0]["grasp_point"] = 3
        with patch.object(semantic.urllib.request, "urlopen", return_value=response(self.value)), \
                self.assertRaisesRegex(ValueError, "ownership"):
            self.select()
        failure = json.loads((Path(self.directory.name) / "insertion_semantic_failure.json").read_text())
        self.assertEqual(failure["response"], self.value)
        self.assertEqual(failure["frame_id"], 100)
        self.assertFalse((Path(self.directory.name) / "insertion_semantics.json").exists())


if __name__ == "__main__":
    unittest.main()
