import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from held_pencil_geometry import HeldPencil


class HeldPencilTests(unittest.TestCase):
    def test_arbitrary_grasp_maps_observed_tip_and_tail_back_exactly(self):
        tcp = np.r_[[.4, -.1, .4], Rotation.from_euler('xyz', [.4, -.9, 1.2]).as_quat()]
        endpoints = np.array([[.43, -.16, .39], [.41, -.03, .45]])
        pencil = HeldPencil.from_observation(tcp, *endpoints)
        np.testing.assert_allclose(pencil.endpoints(tcp), endpoints, atol=1e-12)
        upright = pencil.upright_quaternion(tcp)
        target_tip = [.5, .1, .3]
        result = pencil.endpoints(pencil.tcp_for_tip(target_tip, upright))
        np.testing.assert_allclose(result[0], target_tip, atol=1e-12)
        np.testing.assert_allclose((result[1] - result[0])[:2], [0, 0], atol=1e-12)
        self.assertGreater(result[1, 2], result[0, 2])

    def test_inverted_pen_is_turned_not_mistaken_for_upright(self):
        tcp = [0., 0., .4, 0., 0., 0., 1.]
        pencil = HeldPencil((0., 0., .1), (0., 0., -.05))
        upright = pencil.upright_quaternion(tcp)
        tip, tail = pencil.endpoints(np.r_[tcp[:3], upright])
        self.assertGreater(tail[2], tip[2])
        self.assertAlmostEqual(Rotation.from_quat(upright).magnitude(), np.pi)

    def test_sideways_pen_preview_lifts_before_turning_and_preserves_attachment(self):
        tcp = [0.4, 0., .2, 0., 0., 0., 1.]
        pencil = HeldPencil((.1, .01, 0), (-.07, .01, 0))
        result = pencil.alignment_preview(tcp, clearance_plane_z=.22)
        self.assertFalse(result['motion_ready'])
        np.testing.assert_array_equal(result['poses'][0], tcp)
        np.testing.assert_array_equal(result['poses'][1, 3:], tcp[3:])
        for point in result['poses'][1:]:
            endpoints = pencil.endpoints(point)
            self.assertGreaterEqual(endpoints[:, 2].min(), .25 - 1e-12)
            self.assertAlmostEqual(np.linalg.norm(endpoints[1]-endpoints[0]), .17)
            np.testing.assert_allclose(point[:2], tcp[:2])

    def test_unknown_geometry_is_rejected(self):
        for tip, tail in [((0, 0, 0), (0, 0, 0)), ((np.nan, 0, 0), (.1, 0, 0)),
                          ((0, 0, 0), (.8, 0, 0)), ((2, 0, 0), (2.1, 0, 0))]:
            with self.assertRaises(ValueError):
                HeldPencil(tip, tail)
        with self.assertRaises(ValueError):
            HeldPencil.from_observation([0, 0, .4, 0, 0, 0, 2], [0, 0, .3], [0, 0, .45])


if __name__ == '__main__':
    unittest.main()
