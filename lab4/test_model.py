import unittest

import numpy as np

from .model import initialize, loss_grad, predict, train


class ModelTests(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(8, 3)), rng.normal(size=8)
        params = initialize(3, 4)
        loss, gradients = loss_grad(x, y, params)
        self.assertAlmostEqual(loss, np.mean((predict(x, params) - y)**2) / 2)
        for a, g in zip(params, gradients):
            for idx in np.ndindex(a.shape):
                old = a[idx]
                a[idx] = old + 1e-6
                plus = loss_grad(x, y, params)[0]
                a[idx] = old - 1e-6
                minus = loss_grad(x, y, params)[0]
                a[idx] = old
                self.assertAlmostEqual(g[idx], (plus - minus) / 2e-6, places=6)

    def test_stop(self):
        x = np.zeros((8, 3))
        y = predict(x, initialize(3, 2))
        _, steps, ok = train(x, y, 2)
        self.assertTrue(ok)
        self.assertEqual(steps, 10)
