import itertools
import unittest

import numpy as np

from .attention import attention, count_parameters, example, jacobian, softmax


class AttentionTests(unittest.TestCase):
    def test_sizes(self):
        counts = count_parameters(4, 3)
        self.assertEqual(counts["qkv_total"], 3 * (3 * 3 + 3))
        self.assertEqual(counts["mlp_total"], 312)
        self.assertEqual(count_parameters(4, 3, 5)["mlp_total"], 137)

    def test_permutations(self):
        x, w, b, _ = example()
        y, a = attention(x, w, b)
        for indices in itertools.permutations(range(4)):
            p = np.eye(4)[:, list(indices)]
            yp, ap = attention(x @ p, w, b)
            np.testing.assert_allclose(yp, y @ p, atol=1e-13)
            np.testing.assert_allclose(ap, p.T @ a @ p, atol=1e-13)

    def test_derivatives(self):
        z = np.array([-1., 2., 0.])
        h = 1e-5
        diff = [(softmax(z+h*v)-softmax(z-h*v))/(2*h) for v in np.eye(3)]
        np.testing.assert_allclose(jacobian(z), np.array(diff).T, rtol=1e-8)

    def test_saturation(self):
        z = np.array([-3., 1., 100., 5., -1.])
        j = jacobian(z)
        self.assertTrue(np.all(j.diagonal() > 0))
        self.assertEqual(np.count_nonzero(j), 25)
        np.testing.assert_allclose(j.sum(0), 0, atol=1e-56)
        np.testing.assert_allclose(j, jacobian(z + 1000), atol=0)
