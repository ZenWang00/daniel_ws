import unittest

import numpy as np

from transform_points import transform_points


class TransformPointsTest(unittest.TestCase):
    def test_direction_units_and_input_contract(self):
        # +90 degrees about Z, followed by a nonzero translation.
        t = np.array([[0., -1., 0., .3], [1., 0., 0., -.4],
                      [0., 0., 1., .2], [0., 0., 0., 1.]])
        c = {"T_base_camera": t.tolist(), "frames": {"camera": "color_optical"},
             "translation_unit": "m"}
        pts = [[100., 0., 300.], [0., 200., 400.]]
        actual = transform_points(c, pts, input_unit="mm")
        np.testing.assert_allclose(actual, [[.3, -.3, .5], [.1, -.4, .6]], atol=1e-12)
        restored = (actual - t[:3, 3]) @ t[:3, :3]
        np.testing.assert_allclose(restored, np.array(pts) / 1000, atol=1e-12)
        with self.assertRaises(ValueError):
            transform_points(c, pts, input_frame="depth_optical")
        with self.assertRaises(ValueError):
            transform_points(c, [[np.nan, 0., 1.]])


if __name__ == "__main__":
    unittest.main()
