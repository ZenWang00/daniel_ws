"""Synthetic numeric checks; no devices, network, or files are touched."""

import copy
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from solve_eye_to_hand import difference, inverse, solve_samples


def transform(rotvec, translation):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    t[:3, 3] = translation
    return t


def synthetic(kind="rich", count=20, noise=False):
    rng = np.random.default_rng(324180)
    x = transform([0.4, -0.6, 0.2], [0.48, -0.22, 0.41])
    y = transform([-0.3, 0.15, 0.35], [0.025, -0.013, 0.085])
    samples = []
    for index in range(count):
        if kind == "rich":
            rotation = rng.uniform(-0.65, 0.65, 3)
        elif kind == "translation":
            rotation = np.zeros(3)
        elif kind == "single_axis":
            rotation = [0, 0, -0.7 + 1.4 * index / max(count - 1, 1)]
        elif kind == "one_tilted_pose":
            rotation = [0.7, 0.1, 0] if index == 0 else [0, 0, -0.7 + 1.4 * index / max(count - 1, 1)]
        else:
            raise ValueError(kind)
        g = transform(rotation, np.array([0.4, 0.0, 0.45]) + rng.uniform(-0.12, 0.12, 3))
        c = inverse(x) @ g @ y
        if noise:
            c[:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.001, 3)).as_matrix() @ c[:3, :3]
            c[:3, 3] += rng.normal(0, 0.0003, 3)
            g[:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.0005, 3)).as_matrix() @ g[:3, :3]
            g[:3, 3] += rng.normal(0, 0.0001, 3)
        samples.append({"sample_id": f"pose_{index:02d}", "T_base_ee": g.tolist(),
            "T_camera_marker": c.tolist(), "camera_serial": "synthetic-d405",
            "marker_id": 2, "marker_size_m": 0.04, "robot_frame": "fr3_link0"})
    return samples, x, y


class EyeToHandTest(unittest.TestCase):
    def test_exact_transform_direction_and_leave_one_out(self):
        samples, x, y = synthetic()
        result = solve_samples(samples)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertTrue(result["calibrated"])
        for actual, expected in ((np.array(result["T_base_camera"]), x),
                                 (np.array(result["T_ee_marker"]), y)):
            distance, angle = difference(actual, expected)
            self.assertLess(distance, 1e-10)
            self.assertLess(angle, 1e-8)
        self.assertEqual(result["leave_one_out"]["count"], len(samples))
        self.assertLess(result["leave_one_out"]["translation_m"]["max"], 1e-10)
        # A common wrong implementation (no inverse on G) must not pass this
        # fixture accidentally, nor may the correct returned X be inverted.
        gs, cs = [np.array(s["T_base_ee"]) for s in samples], [np.array(s["T_camera_marker"]) for s in samples]
        wrong_r, wrong_t = cv2.calibrateHandEye([g[:3, :3] for g in gs], [g[:3, 3] for g in gs],
            [c[:3, :3] for c in cs], [c[:3, 3] for c in cs], method=cv2.CALIB_HAND_EYE_PARK)
        wrong = np.eye(4)
        wrong[:3, :3], wrong[:3, 3] = wrong_r, wrong_t.ravel()
        self.assertGreater(np.linalg.norm(wrong - x), 0.1)
        self.assertGreater(np.linalg.norm(inverse(x) - x), 0.1)

    def test_moderate_measurement_noise(self):
        samples, x, _ = synthetic(noise=True)
        result = solve_samples(samples)
        self.assertTrue(result["valid"], result["reasons"])
        distance, angle = difference(np.array(result["T_base_camera"]), x)
        self.assertLess(distance, 0.003)
        self.assertLess(angle, 0.5)

    def test_pure_translation_and_single_axis_are_rejected(self):
        for kind in ("translation", "single_axis"):
            with self.subTest(kind=kind):
                result = solve_samples(synthetic(kind)[0])
                self.assertFalse(result["valid"])
                self.assertFalse(result["calibrated"])
                self.assertIsNone(result["T_base_camera"])
                self.assertIn("parallel_or_insufficient_rotation_axes", result["reasons"])

    def test_one_tilted_pose_is_not_enough_for_redundant_validation(self):
        result = solve_samples(synthetic("one_tilted_pose")[0])
        self.assertFalse(result["valid"])
        self.assertIn("leave_one_out_geometry_or_solver_failed", result["reasons"])

    def test_mixed_metadata_is_rejected(self):
        samples = synthetic()[0]
        for key, value in (("camera_serial", "other-camera"), ("marker_id", 3),
                           ("marker_size_m", 0.041), ("robot_frame", "flange")):
            with self.subTest(key=key):
                changed = copy.deepcopy(samples)
                changed[-1][key] = value
                result = solve_samples(changed)
                self.assertFalse(result["valid"])
                self.assertFalse(result["calibrated"])

    def test_explicit_verified_robot_frame_is_preserved(self):
        samples, x, _ = synthetic()
        for sample in samples:
            sample["robot_frame"] = "base"
        self.assertFalse(solve_samples(samples)["valid"])
        result = solve_samples(samples, robot_frame="base")
        self.assertTrue(result["valid"], result["reasons"])
        self.assertEqual(result["robot_frame"], "base")
        self.assertEqual(result["metadata"]["robot_frame"], "base")
        self.assertLess(difference(np.array(result["T_base_camera"]), x)[0], 1e-10)

    def test_camera_stream_and_frame_metadata_are_preserved_and_locked(self):
        samples = synthetic()[0]
        for sample in samples:
            sample.update(camera_frame="color_optical", camera_stream="color")
        result = solve_samples(samples)
        self.assertTrue(result["valid"])
        self.assertEqual(result["camera_frame"], "color_optical")
        for key, other in (("camera_frame", "infrared_optical"), ("camera_stream", "infrared")):
            changed = copy.deepcopy(samples)
            changed[-1][key] = other
            self.assertFalse(solve_samples(changed)["valid"])

    def test_ee_configuration_must_be_complete_and_constant_when_supplied(self):
        samples = synthetic()[0]
        legacy = solve_samples(samples)
        self.assertTrue(legacy["valid"])
        self.assertFalse(legacy["ee_configuration_check"]["checked"])
        self.assertEqual(legacy["ee_configuration_check"]["status"], "not_provided")
        self.assertIsNone(legacy["F_T_EE"])
        f_t_ee = transform([0.03, -0.02, 0.1], [0.0, 0.0, 0.1034])
        for index, sample in enumerate(samples):
            sample["F_T_EE"] = f_t_ee.tolist()
            sample["robot_state_source"] = "libfranka_read_ssh" if index % 2 else "ros_current_pose"
        result = solve_samples(samples)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertTrue(result["ee_configuration_check"]["checked"])
        self.assertTrue(result["ee_configuration_check"]["consistent"])
        np.testing.assert_array_equal(result["F_T_EE"], f_t_ee)
        self.assertTrue(result["mixed_robot_state_sources"])
        missing = copy.deepcopy(samples)
        missing[-1].pop("F_T_EE")
        result = solve_samples(missing)
        self.assertFalse(result["valid"])
        self.assertIn("F_T_EE_missing_in_some_samples", result["reasons"])
        self.assertIsNone(result["F_T_EE"])
        for kind in ("translation", "rotation"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(samples)
                altered = f_t_ee.copy()
                if kind == "translation":
                    altered[0, 3] += 1e-6
                else:
                    altered[:3, :3] = Rotation.from_rotvec([1e-6, 0, 0]).as_matrix() @ altered[:3, :3]
                changed[-1]["F_T_EE"] = altered.tolist()
                result = solve_samples(changed)
                self.assertFalse(result["valid"])
                self.assertIn("F_T_EE_changed_between_samples", result["reasons"])
                self.assertFalse(result["ee_configuration_check"]["consistent"])
        within_tolerance = copy.deepcopy(samples)
        within_tolerance[-1]["F_T_EE"][0][3] += 5e-9
        self.assertTrue(solve_samples(within_tolerance)["valid"])

    def test_too_few_or_duplicate_poses_are_rejected(self):
        samples = synthetic()[0]
        for records in (samples[:7], [copy.deepcopy(samples[0]) for _ in range(20)]):
            result = solve_samples(records)
            self.assertFalse(result["valid"])
            self.assertIn("too_few_distinct_valid_poses", result["reasons"])

    def test_marker_slip_and_invalid_transforms_are_rejected(self):
        samples = synthetic()[0]
        samples[-1]["T_camera_marker"][0][3] += 0.05
        result = solve_samples(samples)
        self.assertFalse(result["valid"])
        self.assertFalse(result["calibrated"])
        malformed = synthetic()[0]
        malformed[-1]["T_base_ee"][0][0] += 0.1
        result = solve_samples(malformed)
        self.assertFalse(result["valid"])
        self.assertIn("invalid_sample_input", result["reasons"])

    def test_duplicate_pose_cannot_hide_marker_slip(self):
        samples = synthetic()[0]
        slipped = copy.deepcopy(samples[0])
        slipped["sample_id"] = "repeated_pose_with_slip"
        slipped["T_camera_marker"][0][3] += 0.05
        samples.append(slipped)
        result = solve_samples(samples)
        self.assertFalse(result["valid"])
        self.assertIn("translation_m_max_exceeded", result["reasons"])

    def test_collector_quality_gate_is_enforced(self):
        samples = synthetic()[0][:8]
        samples[-1]["quality"] = {"observation_passed": True,
            "robot_pose_valid": True, "ready_for_hand_eye": False}
        result = solve_samples(samples)
        self.assertFalse(result["valid"])
        self.assertEqual(result["valid_sample_count"], 7)
        self.assertIn("too_few_distinct_valid_poses", result["reasons"])

    def test_unresolved_planar_pose_cannot_be_marked_calibrated(self):
        samples = synthetic()[0]
        for sample in samples:
            sample["quality"] = {"observation_passed": True, "robot_pose_valid": True,
                                 "ready_for_hand_eye": True, "planar_ambiguity_resolved": False}
        result = solve_samples(samples)
        self.assertFalse(result["valid"])
        self.assertFalse(result["calibrated"])
        self.assertEqual(result["valid_sample_count"], 0)
        for sample in samples:
            sample["quality"]["planar_ambiguity_resolved"] = True
        self.assertTrue(solve_samples(samples)["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
