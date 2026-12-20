"""Check the benchmark protocol with generated inputs only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.dataset import PROTOCOL, TRIALS, _verify, make_pair
from experiments.metrics import point_rmse, pose_errors, success, summarize


class TestMetrics(unittest.TestCase):
    def test_known_rotation_and_translation(self):
        estimate = np.eye(4)
        estimate[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
        estimate[:3, 3] = [0, 3, -4]
        r, t = pose_errors(estimate, np.eye(4))
        self.assertAlmostEqual(r, 30)
        self.assertAlmostEqual(t, 5)
        on_axis = np.array([[1.0, 0, 0], [-3.0, 0, 0]])
        self.assertAlmostEqual(point_rmse(on_axis, estimate, np.eye(4)), 5)
        self.assertTrue(np.isnan(point_rmse(on_axis, None, np.eye(4))))

    def test_success_and_denominators(self):
        self.assertFalse(success(5.0, 0.0))
        self.assertFalse(success(0.0, 0.05))
        self.assertTrue(success(4.999, 0.04999))
        r = [1.0, 5.0, 3.0, np.nan, 0.0]
        t = [0.01, 0.0, 0.03, np.nan, 0.05]
        result = summarize(r, t, initial_ok=[True, True, False, False, False])
        self.assertEqual(result["n"], 5)
        self.assertEqual(result["valid"], 4)
        self.assertEqual(result["success"], 2)
        self.assertAlmostEqual(result["sr"], 40)
        self.assertAlmostEqual(result["strict"], 20)
        self.assertAlmostEqual(result["loose"], 80)
        self.assertAlmostEqual(result["kept"], 50)
        self.assertAlmostEqual(result["repaired"], 100 / 3)
        self.assertAlmostEqual(result["mean_rre"], 2.25)
        self.assertTrue(np.isnan(summarize([1.0], [0.0], [False])["kept"]))

    def test_retentions_share_a_pose(self):
        self.assertEqual(TRIALS, 3798)
        cloud = np.random.default_rng(5).normal(size=(2048, 3))
        previous = None
        for percent, n in zip(PROTOCOL["retentions"], (410, 512, 614, 717, 819)):
            sample = make_pair(cloud, 42, PROTOCOL["seeds"][0], percent)
            x, y, truth = sample
            self.assertEqual(x.shape, (n, 3))
            self.assertEqual(y.shape, (n, 3))
            if previous is not None:
                for old, new in zip(previous[:2], sample[:2]):
                    np.testing.assert_allclose(new[-len(old) :], old, atol=1e-12)
                np.testing.assert_array_equal(previous[2], truth)
            previous = sample

    def test_missing_or_incorrect_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.h5"
            with self.assertRaisesRegex(FileNotFoundError, "docs/DATASET.md"):
                _verify(path, "0" * 64)
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                _verify(path, "0" * 64)

    def test_inverse_perturbation(self):
        cloud = np.random.default_rng(12).normal(size=(2048, 3))
        with patch.dict(PROTOCOL, noise_sigma=0.0):
            x, y, truth = make_pair(cloud, 1, 1, 100)
        recovered = x @ truth[:3, :3].T + truth[:3, 3]
        joined = np.concatenate((recovered, y))
        np.testing.assert_allclose(
            joined[joined[:, 0].argsort()], cloud[cloud[:, 0].argsort()], atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
