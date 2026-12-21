"""Offline reference-solver contract and geometry regressions; no device access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import solve_provisional_session as solver
from joint_reprojection_diagnostic import object_points
from solve_eye_to_hand import inverse
from transform_points import transform_points


# Schema-only mount04 contract. No private calibration or captured sample is
# needed in a clean checkout; numerical fixtures below are entirely synthetic.
EXPORT_KEYS = {
    "schema_version", "baseline_id", "created_utc", "status", "valid", "calibrated",
    "calibration_valid", "independent_validation_passed", "physical_accuracy_verified",
    "robot_configuration_updated", "notice", "translation_unit", "transform_convention",
    "frames", "camera", "marker", "T_base_camera", "T_camera_base", "T_ee_marker",
    "F_T_EE", "camera_origin_in_base_m", "camera_orientation_in_base_quaternion_xyzw",
    "method", "dataset", "validation", "source_hashes", "provenance",
}
EXPORT_OBJECT_KEYS = {
    "validation": {
        "formal_solver_reasons", "formal_geometry", "formal_thresholds_unchanged",
        "training_mean_corner_rms_px", "training_all_frames_corner_rms_px",
        "joint_matrix_residuals", "joint_matrix_residual_failures", "matrix_methods",
        "matrix_method_comparison", "leave_one_out_pooled_rms_px",
        "leave_one_out_geometry_passed", "independent_holdout_count", "interpretation",
    },
    "dataset": {"sample_count", "frame_count", "samples"},
    "marker": {"dictionary", "id", "measured_black_edge_m", "mount_epoch"},
    "camera": {"serial", "stream", "intrinsics"},
    "frames": {"base", "camera", "end_effector", "marker"},
    "method": {"name", "objective", "settings", "selection"},
    "provenance": {"source_calibration_sha256", "source_session", "supporting_data_location"},
}


def transform(rotation, translation):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    value[:3, 3] = translation
    return value


def fixture(root, *, bad_frames=False, geometry="diverse"):
    x = transform([.25, -.35, .18], [.42, -.18, .31])
    y = transform([-.15, .08, .22], [.025, -.01, .08])
    intrinsics = dict(width=1280, height=720, fx=650., fy=650., ppx=640., ppy=360.,
                      distortion_model="distortion.none", coeffs=[0.] * 5)
    rotations = [[.3, -.5, .2], [-.4, .2, .5], [.5, .4, -.3], [-.2, -.5, -.4]]
    if geometry == "translation":
        rotations = [[0., 0., 0.]] * 4
    elif geometry == "single_axis":
        rotations = [[0., 0., angle] for angle in (.1, .4, .7, 1.)]
    paths = []
    for index, rotation in enumerate(rotations):
        c = transform(rotation, [.015 * index, -.01 * index, .40 + .03 * index])
        points = object_points(.04) @ c[:3, :3].T + c[:3, 3]
        corners = points[:, :2] / points[:, 2, None] * [650., 650.] + [640., 360.]
        frames = [dict(index=i, observation_passed=True, corners_px=corners.tolist()) for i in range(20)]
        if bad_frames:
            for i in (2, 7, 15):
                frames[i] = dict(index=i, observation_passed=False, errors=["Marker not visible"])
        sample = dict(schema_version=1, sample_id=f"synthetic-pose-{index}",
                      camera_serial="synthetic", dictionary="DICT_6X6_50", marker_id=2,
                      marker_size_m=.04, robot_frame="base", camera_frame="color_optical",
                      camera_stream="color", corner_refinement="apriltag", color_intrinsics=intrinsics,
                      F_T_EE=np.eye(4).tolist(), T_base_ee=(x @ c @ inverse(y)).tolist(),
                      T_camera_marker=c.tolist(), frames=frames,
                      quality=dict(observation_passed=True, robot_pose_valid=True,
                                   planar_ambiguity_resolved=True, ready_for_hand_eye=True))
        path = root / "samples" / f"pose_{index + 1:03d}" / "sample.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sample))
        paths.append(path)
    return paths, x, y


class ProvisionalSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.paths, cls.x, cls.y = fixture(cls.root, bad_frames=True)
        cls.originals = [path.read_bytes() for path in cls.paths]
        cls.output = cls.root / "reports" / "revision_4"
        cls.result = solver.solve_provisional_session(cls.paths, {
            "session_id": "synthetic-session", "session_root": str(cls.root)}, cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_four_poses_recover_transforms_and_mount04_contract(self):
        result = self.result
        np.testing.assert_allclose(result["T_base_camera"], self.x, atol=2e-5)
        np.testing.assert_allclose(result["T_ee_marker"], self.y, atol=2e-5)
        np.testing.assert_allclose(np.array(result["T_base_camera"]) @ result["T_camera_base"], np.eye(4), atol=1e-10)
        self.assertEqual(set(result), EXPORT_KEYS)
        for key, expected in EXPORT_OBJECT_KEYS.items():
            self.assertEqual(set(result[key]), expected, key)
        for key in ("valid", "calibrated", "calibration_valid", "independent_validation_passed",
                    "physical_accuracy_verified", "robot_configuration_updated"):
            self.assertIs(result[key], False)
        self.assertEqual(result["dataset"]["sample_count"], 4)
        self.assertEqual(result["dataset"]["frame_count"], 80)
        self.assertEqual(result["method"]["settings"], solver.SETTINGS)
        self.assertEqual(result["validation"]["formal_solver_reasons"], ["too_few_distinct_valid_poses"])
        self.assertFalse(result["validation"]["formal_geometry"]["valid"])
        self.assertTrue(json.loads((self.output / "candidate_geometry.json").read_text())["valid"])
        json.dumps(result, allow_nan=False)

    def test_bad_frames_are_documented_without_mutating_originals(self):
        selections = json.loads((self.output / "frame_selection.json").read_text())["samples"]
        self.assertEqual([path.read_bytes() for path in self.paths], self.originals)
        for path, selection, record in zip(self.paths, selections, self.result["dataset"]["samples"]):
            self.assertEqual(selection["used_frame_count"], 17)
            self.assertEqual(selection["rejected_frame_positions"], [2, 7, 15])
            self.assertNotIn(7, selection["used_frame_indices"])
            self.assertEqual(record["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(self.root / record["source_session_path"], path)
        source = self.output / "calibration.source.json"
        self.assertEqual(self.result["provenance"]["source_calibration_sha256"], solver.sha256(source))
        self.assertNotIn("provenance", json.loads(source.read_text()))

    def test_existing_consumers_accept_export(self):
        points = np.array([[.01, .02, .5], [.1, -.02, .4]])
        np.testing.assert_allclose(transform_points(self.result, points),
                                   points @ self.x[:3, :3].T + self.x[:3, 3], atol=2e-5)
        franka_dir = Path(__file__).resolve().parents[1] / "franka_stream"
        spec = importlib.util.spec_from_file_location("provisional_capture_consumer", franka_dir / "pencil_mugs_capture.py")
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(franka_dir), *sys.path]):
            spec.loader.exec_module(module)
        module.validate_camera(self.result, "synthetic", self.result["camera"]["intrinsics"])

    def test_existing_revision_is_never_rewritten(self):
        before = (self.output / "calibration.json").read_bytes()
        with self.assertRaises(FileExistsError):
            solver.solve_provisional_session(self.paths, {
                "session_id": "again", "session_root": str(self.root)}, self.output)
        self.assertEqual(before, (self.output / "calibration.json").read_bytes())

    def test_three_poses_and_duplicate_paths_are_rejected_before_optimization(self):
        for name, paths in (("three", self.paths[:3]), ("duplicate", [self.paths[0]] * 4)):
            output = self.root / name
            with self.subTest(name=name), patch.object(solver.diagnostic, "run_diagnostic") as fit:
                with self.assertRaises(ValueError):
                    solver.solve_provisional_session(paths, {
                        "session_id": name, "session_root": str(self.root)}, output)
                fit.assert_not_called()
                self.assertTrue((output / "error.json").is_file())
                self.assertFalse((output / "calibration.json").exists())

    def test_degenerate_geometries_reject_without_partial_export(self):
        for kind in ("translation", "single_axis"):
            root = self.root / kind
            paths, _, _ = fixture(root, geometry=kind)
            with self.subTest(kind=kind), patch.object(solver.diagnostic, "run_diagnostic") as fit:
                with self.assertRaisesRegex(ValueError, "geometry"):
                    solver.solve_provisional_session(paths, {
                        "session_id": kind, "session_root": str(root)}, root / "result")
                fit.assert_not_called()
                self.assertFalse((root / "result/calibration.json").exists())

    def test_changed_tool_or_intrinsics_reject_entire_session(self):
        for kind in ("tool", "intrinsics"):
            root = self.root / kind
            paths, _, _ = fixture(root)
            last = json.loads(paths[-1].read_text())
            if kind == "tool":
                last["F_T_EE"][0][3] += .001
            else:
                last["color_intrinsics"]["fx"] += 1
            paths[-1].write_text(json.dumps(last))
            with self.subTest(kind=kind), patch.object(solver.diagnostic, "run_diagnostic") as fit:
                with self.assertRaises(ValueError):
                    solver.solve_provisional_session(paths, {
                        "session_id": kind, "session_root": str(root)}, root / "result")
                fit.assert_not_called()

    def test_failed_sensitivity_is_reported_without_hiding_full_fit(self):
        output = self.root / "sensitivity-failure"
        full = json.loads((self.output / "joint_fit.json").read_text())
        with patch.object(solver.diagnostic, "run_diagnostic", side_effect=[full, ValueError("singular fold"),
                ValueError("singular fold"), ValueError("singular fold"), ValueError("singular fold")]):
            result = solver.solve_provisional_session(self.paths, {
                "session_id": "sensitivity-failure", "session_root": str(self.root)}, output)
        self.assertIsNone(result["validation"]["leave_one_out_pooled_rms_px"])
        self.assertFalse(result["validation"]["leave_one_out_geometry_passed"])
        self.assertEqual(result["T_base_camera"], self.result["T_base_camera"])
        self.assertIn("singular fold", (output / "leave_one_out_summary.json").read_text())

    def test_offline_session_uses_only_manifest_and_preserves_old_on_hash_failure(self):
        root = self.root / "saved-session"
        paths, _, _ = fixture(root)
        manifest = {"schema_version": 1, "session_id": "saved-session", "samples": [
            {"source_session_path": str(path.relative_to(root)), "sha256": solver.sha256(path),
             "capture_gates_passed": True} for path in paths]}
        (root / "session.json").write_text(json.dumps(manifest))
        # A JSON elsewhere in reports must never be discovered as a fifth pose.
        extra = root / "reports" / "old" / "fit_inputs" / "sample.json"
        extra.parent.mkdir(parents=True)
        extra.write_text("This deliberately is not a sample")
        with patch.object(solver, "solve_provisional_session", return_value=self.result) as solve:
            result = solver.solve_saved_session(root)
        self.assertEqual(solve.call_args.args[0], paths)
        self.assertEqual(json.loads((root / "calibration.json").read_text()), result)
        before = (root / "calibration.json").read_bytes()
        paths[-1].write_text(paths[-1].read_text() + " ")
        with patch.object(solver, "solve_provisional_session") as solve:
            with self.assertRaisesRegex(ValueError, "hash"):
                solver.solve_saved_session(root)
            solve.assert_not_called()
        self.assertEqual((root / "calibration.json").read_bytes(), before)
        self.assertEqual(len(list((root / "reports").glob("offline_*/error.json"))), 1)

    def test_offline_session_does_not_publish_after_manifest_change(self):
        root = self.root / "concurrent-session"
        paths, _, _ = fixture(root)
        manifest = {"schema_version": 1, "session_id": "concurrent-session", "samples": [
            {"source_session_path": str(path.relative_to(root)), "sha256": solver.sha256(path),
             "capture_gates_passed": True} for path in paths]}
        manifest_path = root / "session.json"
        manifest_path.write_text(json.dumps(manifest))
        def change_manifest(*args):
            manifest_path.write_text(json.dumps(dict(manifest, changed=True)))
            return self.result
        with patch.object(solver, "solve_provisional_session", side_effect=change_manifest):
            with self.assertRaisesRegex(ValueError, "Session changed"):
                solver.solve_saved_session(root)
        self.assertFalse((root / "calibration.json").exists())


if __name__ == "__main__":
    unittest.main()
