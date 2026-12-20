"""Exercise the native solver and Python API on generated geometry."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bpv import refine, variants
from bpv.geometry import apply_T
from examples.demo import errors, make_example


class TestRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.truth = make_example()

    def test_partial_registration(self):
        before = self.x.copy(), self.y.copy()
        pose, diagnostics = refine(self.x, self.y)
        rre, rte = errors(pose, self.truth)
        self.assertLess(rre, 0.25)
        self.assertLess(rte, 0.002)
        self.assertGreater(diagnostics["iterations"], 0)
        self.assertGreater(diagnostics["alpha"], 0)
        self.assertLessEqual(diagnostics["alpha"], 1)
        np.testing.assert_array_equal(self.x, before[0])
        np.testing.assert_array_equal(self.y, before[1])

    def test_initial_pose_is_composed(self):
        target = apply_T(self.truth, self.x)
        initial = self.truth.copy()
        initial[:3, :3] = Rotation.from_euler("x", 1, degrees=True).as_matrix() @ initial[:3, :3]
        initial[:3, 3] += [0.001, 0, 0]
        pose, _ = refine(self.x, target, initial)
        correction, _ = refine(apply_T(initial, self.x), target)
        np.testing.assert_allclose(pose, correction @ initial, atol=1e-10)
        np.testing.assert_allclose(pose, self.truth, atol=5e-5)

    def test_identity_non_contiguous_float32_input(self):
        points = self.x.astype(np.float32)[::2]
        self.assertFalse(points.flags.c_contiguous)
        pose, _ = refine(points, points)
        np.testing.assert_allclose(pose, np.eye(4), atol=1e-9)

    def test_ablations(self):
        x, y = self.x[:340], self.y[:410]
        poses, iterations = variants(x, y, return_iterations=True)
        self.assertEqual(
            set(poses), {"core", "space", "bidir", "joint", "hard30", "hard50", "v1", "fast"}
        )
        for key, tolerance in (("v1", 0), ("fast", None)):
            estimate, info = refine(x, y, tol=tolerance)
            np.testing.assert_allclose(poses[key], estimate, atol=1e-10)
            self.assertEqual(iterations[key], info["iterations"])
        for name in ("hard30", "hard50"):
            self.assertTrue(any(np.allclose(poses[name], p) for p in (np.eye(4), poses["joint"])))

    def test_input_validation(self):
        for cloud in (
            np.zeros((30, 3)),
            self.x[:15],
            self.x[:, :2],
            self.x.ravel(),
            np.full((30, 3), np.nan),
            np.full((30, 3), np.inf),
        ):
            with self.assertRaises(ValueError):
                refine(cloud, self.y)
        for pose in (np.diag([1, 1, -1, 1]), np.eye(3), 2 * np.eye(4)):
            with self.assertRaises(ValueError):
                refine(self.x, self.y, pose)
        for tol in (-1, np.nan):
            with self.assertRaises(ValueError):
                refine(self.x, self.y, tol=tol)


if __name__ == "__main__":
    unittest.main()
