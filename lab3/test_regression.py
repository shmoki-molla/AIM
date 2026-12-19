import unittest

import numpy as np

from .data import load, linear_cv, scores
from .__main__ import fit


class RegressionTests(unittest.TestCase):
    def test_ols(self):
        _, x, y = load()
        b, e, variance, se, margin, q = fit(x, y)
        design = np.column_stack((np.ones(len(y)), x))
        np.testing.assert_allclose(design.T @ e, 0, atol=1e-8)
        np.testing.assert_allclose(se**2, variance * np.diag(np.linalg.inv(design.T @ design)))
        self.assertAlmostEqual(variance, 0.5909638, places=6)
        self.assertEqual(np.count_nonzero(abs(b) > margin), 3)
        self.assertEqual(q.shape, (82, 25))

    def test_cv(self):
        _, x, y = load()
        self.assertAlmostEqual(scores(y, linear_cv(x, y))[0], 1.037388, places=5)
