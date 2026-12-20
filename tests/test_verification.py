"""Small analytical checks for the bidirectional verification rules."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bpv.geometry import apply_T, prepare
from bpv.verification import closure, combine, damping, step, support


def pose(angle, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    matrix[:3, 3] = translation
    return matrix


class TestVerification(unittest.TestCase):
    def test_short_rotation_arc(self):
        forward = pose(170, [0, 3, 1])
        backward = pose(-170, [2, 1, -1])
        np.testing.assert_allclose(combine(forward, backward), pose(180, [1, 2, 0]), atol=1e-12)
        np.testing.assert_allclose(
            combine(backward, forward), combine(forward, backward), atol=1e-12
        )

    def test_disagreement_in_both_directions(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(40, 3)), rng.normal(size=(30, 3))
        F = pose(0, [3, -4, 0])
        self.assertAlmostEqual(closure(x, y, F, F), 0.0)
        self.assertAlmostEqual(closure(x, y, F, np.eye(4)), 5.0)
        self.assertAlmostEqual(closure(y, x, np.linalg.inv(F), np.eye(4)), 5.0)

    def test_support_and_step(self):
        xyz = np.random.default_rng(9).normal(size=(90, 3))
        transform = pose(20, [4, 0, -2])
        x, y = prepare(xyz, 16), prepare(apply_T(transform, xyz), 16)
        self.assertAlmostEqual(support(x, y, transform, 1.25), 1.0)
        np.testing.assert_allclose(step(transform, 0.25), pose(5, [1, 0, -0.5]), atol=1e-12)

    def test_damping(self):
        self.assertEqual(damping(0.5, 10), 1.0)
        self.assertEqual(damping(0.8, 10), 1.0)
        self.assertEqual(damping(0.0, 0), 1.0)
        self.assertAlmostEqual(damping(0.25, 2), 1 / 3)
        self.assertLess(damping(0.25, 4), damping(0.25, 2))
        self.assertAlmostEqual(damping(0.15, 2, threshold=0.3), 1 / 3)


if __name__ == "__main__":
    unittest.main()
