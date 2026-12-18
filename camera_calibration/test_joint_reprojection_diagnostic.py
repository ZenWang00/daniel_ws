"""Synthetic offline regression: recover known transforms and detect bad holdout.

No camera/robot access; pinhole rays are mathematical fixtures. The SDK import
is used by the diagnostic module only for pixel deprojection when loading JSON.
"""
import copy
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from joint_reprojection_diagnostic import check_inputs, local_jacobian, object_points, pack, run_diagnostic
from solve_eye_to_hand import difference, inverse


def transform(r, t):
    m = np.eye(4); m[:3, :3] = Rotation.from_rotvec(r).as_matrix(); m[:3, 3] = t
    return m


class JointDiagnosticTest(unittest.TestCase):
    def test_known_xy_and_holdout_isolation(self):
        rng = np.random.default_rng(108)
        x = transform([.25, -.35, .18], [.42, -.18, .31])
        y = transform([-.15, .08, .22], [.025, -.01, .08])
        pts = object_points(.04)
        observations = []
        for i in range(9):
            c = transform(rng.normal(size=3) * .4,
                          [rng.uniform(-.08, .08), rng.uniform(-.06, .06), rng.uniform(.35, .60)])
            p = pts @ c[:3, :3].T + c[:3, 3]
            q = p[:, :2] / p[:, 2, None]
            # Twenty frames reduce pixel noise, not the required pose count.
            clouds = q + rng.normal(size=(20, 4, 2)) * (.01 / 650)
            observations.append({"id": str(i), "path": str(Path('/synthetic') / str(i)), "sha256": str(i),
                                 "G": x @ c @ inverse(y), "C": c, "F_T_EE": np.eye(4),
                                 "metadata": {"marker_size_m": .04}, "candidates": [c],
                                 "rays": clouds, "mean_rays": clouds.mean(axis=0), "focal": np.array([650., 650.]),
                                 "frame_indices": list(range(20))})
        train, good = observations[:8], observations[8:]
        report = run_diagnostic(train, good, jitter_starts=1, branch_starts=0)
        best = report['diagnostic_methods']['joint_reprojection']
        dx = difference(x, np.array(best['T_base_camera']))
        dy = difference(y, np.array(best['T_ee_marker']))
        self.assertLess(dx[0], .0001); self.assertLess(dx[1], .03)
        self.assertLess(dy[0], .0001); self.assertLess(dy[1], .03)
        self.assertLess(best['holdout']['mean_ray_corner_rms_px'], .02)
        self.assertFalse(report['valid']); self.assertFalse(report['calibrated'])
        self.assertEqual(len(best['holdout']['samples'][0]['per_frame_corner_rms_px']), 20)
        z = pack(np.array(best['T_base_camera']), np.array(best['T_ee_marker']))
        equivalent = z.copy()
        equivalent[:3] += 2 * np.pi * z[:3] / np.linalg.norm(z[:3])
        np.testing.assert_allclose(local_jacobian(z, train, pts), local_jacobian(equivalent, train, pts),
                                   rtol=1e-6, atol=1e-4)
        bad = copy.deepcopy(good)
        bad[0]['rays'][:, :, 0] += 12 / 650
        bad[0]['mean_rays'] = bad[0]['rays'].mean(axis=0)
        other = run_diagnostic(train, bad, jitter_starts=1, branch_starts=0)
        changed = other['diagnostic_methods']['joint_reprojection']
        # Corrupting holdout cannot change training, initialization or selection.
        np.testing.assert_array_equal(best['T_base_camera'], changed['T_base_camera'])
        np.testing.assert_array_equal(best['T_ee_marker'], changed['T_ee_marker'])
        self.assertGreater(changed['holdout']['mean_ray_corner_rms_px'], 11)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            check_inputs(train, [train[0]])


if __name__ == '__main__':
    unittest.main()
