import csv
import unittest

import numpy as np

from .optimization import X, Y, INITIAL, RATES, function, golden, gradient, loss, minima, train
from .__main__ import OUT


class OptimizationTests(unittest.TestCase):
    def test_minimum(self):
        self.assertAlmostEqual(golden(lambda t: (t+1)**2, -3, 5), -1, places=8)
        z, = minima()
        self.assertAlmostEqual(z, .38032153, places=7)
        self.assertAlmostEqual(function(z), .32860365747, places=9)

    def test_difference(self):
        p = np.array([-.3, 1., .6])
        a = np.column_stack((X**2, X, np.ones_like(X)))
        expected = 2*a.T @ (a@p - Y) + .2*p
        np.testing.assert_allclose(gradient("quadratic", X, Y, p, .1), expected, atol=1e-8)

    def test_linear_solution(self):
        a = np.column_stack((X, np.ones_like(X)))
        for penalty in (0., .1):
            optimum = np.linalg.solve(a.T@a + penalty*np.eye(2), a.T@Y)
            p, _ = train("linear", "GD", 12, penalty)
            np.testing.assert_allclose(p, optimum, atol=1e-7)

    def test_optimizers(self):
        for method in RATES:
            _, history = train("relu", method, 12 if method == "GD" else 4, epochs=50)
            self.assertLess(history[-1], history[0])

    def test_saved_results(self):
        expected = {(model, method, batch, penalty) for model in INITIAL for method in RATES
                    for batch in ([12] if method == "GD" else [2, 4, 6]) for penalty in (0., .1)}
        with (OUT / "metrics.csv").open(encoding="utf-8") as src:
            for row in csv.DictReader(src):
                model, penalty = row["model"], float(row["lambda"])
                expected.remove((model, row["method"], int(row["batch"]), penalty))
                p = np.array([float(row[f"p{i+1}"]) for i in range(len(INITIAL[model]))])
                self.assertAlmostEqual(loss(model, X, Y, p, 0), float(row["SSE"]))
                self.assertAlmostEqual(loss(model, X, Y, p, penalty), float(row["objective"]))
        self.assertFalse(expected)
