import unittest

import numpy as np

from matrix_als import fit, fit_observed


class FactorizationTests(unittest.TestCase):
    def test_observed_updates_against_numpy(self):
        # Unsorted ratings include a duplicate, a zero and entirely unseen entities.
        r = np.array([2, 0, 2, 0, 1, 2])
        c = np.array([0, 2, 0, 0, 1, 1])
        v = np.array([1., 0., 3., -2., 5., 4.])
        model = fit_observed(r, c, v, shape=(4, 5), rank=2, regularization=.2,
                             seed=8, iterations=3)
        right = np.random.default_rng(8).standard_normal((5, 2))
        left = np.zeros((4, 2))
        for _ in range(3):
            for groups, others, fixed, out in [(r, c, right, left), (c, r, left, right)]:
                for i in range(len(out)):
                    mask = groups == i
                    design = fixed[others[mask]]
                    if len(design):
                        a = np.vstack([design, np.eye(2) * np.sqrt(.2 * len(design))])
                        out[i] = np.linalg.lstsq(a, np.r_[v[mask], 0., 0.], rcond=None)[0]
                    else:
                        out[i] = 0
        np.testing.assert_allclose(model.rows, left, atol=1e-12)
        np.testing.assert_allclose(model.columns, right, atol=1e-12)

    def test_missing_prediction_and_svd(self):
        m = fit([[1, 2, np.nan], [2, 4, 6]], rank=1, iterations=50,
                regularization=1e-5, seed=2)
        self.assertAlmostEqual(m.predict(0, 2), 3, places=2)
        u, s, vt = m.svd()
        np.testing.assert_allclose((u * s) @ vt, m.rows @ m.columns.T)
        np.testing.assert_allclose(vt @ vt.T, np.eye(len(s)))

    def test_threaded_fit_matches_serial(self):
        rng = np.random.default_rng(12)
        matrix = rng.normal(size=(110, 90))
        matrix[rng.random(matrix.shape) < .4] = np.nan
        opts = dict(rank=8, iterations=3, seed=1)
        serial = fit(matrix, threads=1, **opts)
        threaded = fit(matrix, threads=4, **opts)
        np.testing.assert_array_equal(serial.rows, threaded.rows)
        np.testing.assert_array_equal(serial.columns, threaded.columns)

    def test_invalid_inputs(self):
        for matrix in [[[np.nan]], [[np.inf]], [[1j]]]:
            with self.assertRaises(ValueError):
                fit(matrix, rank=1)
        with self.assertRaises(IndexError):
            fit_observed([-1], [0], [3], shape=(2, 2), rank=1)
        with self.assertRaises(ValueError):
            fit([[1]], rank=1, regularization=0)
