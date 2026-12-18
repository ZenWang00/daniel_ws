import unittest
import numpy as np

from pencil_mugs_keypoints import rasterize_points


class NativeDepthTests(unittest.TestCase):
    def test_nearest_surface_wins_and_holes_are_not_filled(self):
        xyz = np.array([[.1, .2, .6], [.2, .4, 1.2], [np.nan, 0, 1], [0, 0, 0], [1, 1, 1.]])
        uv = np.array([[.25, .25], [.25, .25], [.5, .5], [.75, .75], [1.1, 1.1]])
        result = rasterize_points(xyz, uv, 4, 4)
        np.testing.assert_allclose(result[1, 1], xyz[0])
        self.assertEqual(np.isfinite(result).all(axis=-1).sum(), 1)
        self.assertTrue(np.isnan(result[0, 0]).all())

    def test_points_do_not_wrap_around_image_edges(self):
        xyz = np.array([[0, 0, 1.], [0, 0, 1.]])
        uv = np.array([[-.3, .5], [.5, 1.]])
        self.assertTrue(np.isnan(rasterize_points(xyz, uv, 4, 4)).all())

    def test_mismatched_point_and_texture_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            rasterize_points(np.zeros((3, 3)), np.zeros((2, 2)), 10, 10)


if __name__ == '__main__':
    unittest.main()
