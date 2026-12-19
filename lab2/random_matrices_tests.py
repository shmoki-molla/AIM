"""Проверки законов, спектров, нормировки и полного эксперимента."""

import csv
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lab2.random_matrices import (
    CONSTRUCTIONS, DISTRIBUTIONS, SIZES, analyze_ensemble, bernoulli_2x2_exact,
    generate_ensemble, wigner_cdf, wigner_density,
)


class RandomMatricesTests(unittest.TestCase):
    def test_symmetry_and_reproducibility(self):
        for mode in CONSTRUCTIONS:
            for law in DISTRIBUTIONS:
                for size in SIZES:
                    with self.subTest(mode=mode, law=law, size=size):
                        a = generate_ensemble(size, 1000, law, np.random.default_rng(7), mode)
                        np.testing.assert_array_equal(a, a.transpose(0, 2, 1))
                        np.testing.assert_array_equal(a, generate_ensemble(size, 1000, law, np.random.default_rng(7), mode))
                        if law == "bernoulli":
                            allowed = (-1, 1) if mode == "symmetric" else (-2, 0, 2)
                            self.assertTrue(np.isin(a, allowed).all())

    def test_generation_statistics(self):
        for mode in CONSTRUCTIONS:
            a = generate_ensemble(2, 100_000, "normal", np.random.default_rng(14), mode)
            diagonal = a[:, 0, 0]
            off_diagonal = a[:, 0, 1]
            self.assertAlmostEqual(diagonal.mean(), 0, delta=0.025)
            self.assertAlmostEqual(off_diagonal.mean(), 0, delta=0.025)
            self.assertAlmostEqual(diagonal.std(), 2 if mode == "symmetrize" else 1, delta=0.025)
            self.assertAlmostEqual(off_diagonal.std(), math.sqrt(2) if mode == "symmetrize" else 1, delta=0.025)
        a = generate_ensemble(2, 100_000, "bernoulli", np.random.default_rng(14), "symmetric")
        self.assertAlmostEqual(np.mean(a[:, 0, 1] == 1), 0.5, delta=0.01)

    def test_fixed_pair_and_normalization(self):
        a = np.array([np.diag([8, -2, 3, 1]), np.diag([11, -1, 7, 3])], dtype=float)
        before = a.copy()
        result = analyze_ensemble(a, "normal", "symmetric")
        np.testing.assert_array_equal(result.eigenvalues, [[-2, 1, 3, 8], [-1, 3, 7, 11]])
        np.testing.assert_array_equal(result.gaps, [2, 4])
        self.assertEqual(result.pair_index, 1)
        self.assertAlmostEqual(result.normalized_gaps.mean(), 1)
        np.testing.assert_array_equal(a, before)

    def test_all_bernoulli_2x2_matrices(self):
        for mode in CONSTRUCTIONS:
            matrices = []
            for entries in product((-1, 1), repeat=4 if mode == "symmetrize" else 3):
                if mode == "symmetrize":
                    a = np.array(entries).reshape(2, 2)
                    matrices.append(a + a.T)
                else:
                    a, b, c = entries
                    matrices.append([[a, b], [b, c]])
            result = analyze_ensemble(matrices, "bernoulli", mode)
            exact = bernoulli_2x2_exact(mode)
            np.testing.assert_allclose(np.sort(result.gaps), np.sort(exact["enumerated_gaps"]), atol=1e-12)
            self.assertAlmostEqual(result.mean_gap, exact["mean"])
            for gap, probability in zip(exact["gaps"], exact["probabilities"]):
                self.assertAlmostEqual(np.mean(np.isclose(result.gaps, gap)), probability)

    def test_gaussian_2x2_against_exact_spacing(self):
        a = generate_ensemble(2, 20_000, "normal", np.random.default_rng(3))
        result = analyze_ensemble(a, "normal", "symmetrize")
        analytic = np.hypot(a[:, 0, 0] - a[:, 1, 1], 2 * a[:, 0, 1])
        np.testing.assert_allclose(result.gaps, analytic, atol=1e-12)
        self.assertAlmostEqual(result.mean_gap, 2 * math.sqrt(math.pi), delta=0.05)
        self.assertLess(result.ks_distance, 0.02)

    def test_wigner_integral_and_mean(self):
        x = np.linspace(0, 10, 100_001)
        integration = getattr(np, "trapezoid", np.trapz if hasattr(np, "trapz") else None)
        self.assertAlmostEqual(integration(wigner_density(x), x), 1, places=7)
        self.assertAlmostEqual(integration(x * wigner_density(x), x), 1, places=7)
        np.testing.assert_array_equal(wigner_density([-1, 0]), [0, 0])
        np.testing.assert_array_equal(wigner_cdf([-1, 0]), [0, 0])

    def test_invalid_inputs(self):
        for size, count, law, mode in [(1, 10, "normal", "symmetric"),
                                      (2, 0, "normal", "symmetric"),
                                      (2, 10, "unknown", "symmetric"),
                                      (2, 10, "normal", "unknown")]:
            with self.assertRaises(ValueError):
                generate_ensemble(size, count, law, np.random.default_rng(1), mode)
        for a in [[], [[[1, 2], [0, 1]]], [[[1, 0], [0, 1]]], [[[1, np.nan], [np.nan, 2]]]]:
            with self.assertRaises(ValueError):
                analyze_ensemble(a, "normal", "symmetric")
        with self.assertRaises(ValueError):
            analyze_ensemble([[[1, 0], [0, 2]]], "normal", "symmetric", pair_index=1)

    def test_complete_experiment_outputs(self):
        from lab2.experiment import run_experiment
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            output = Path(folder)
            results = run_experiment(count=1000, output=output)
            self.assertEqual(len(results), 12)
            metadata = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["count"], 1000)
            self.assertEqual(len(metadata["ensembles"]), 12)
            self.assertEqual(len(list((output / "figures").glob("*.png"))), 4)
            files = list((output / "data").glob("*.csv"))
            self.assertEqual(len(files), 12)
            for path in files:
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.reader(stream))
                self.assertEqual(len(rows), 1001)
                self.assertAlmostEqual(np.mean([float(row[-1]) for row in rows[1:]]), 1)
            self.assertIn("пункт 10", (output / "report.md").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            run_experiment(count=999)


if __name__ == "__main__":
    unittest.main()
