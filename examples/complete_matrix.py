"""Recover the missing entries in a rank-one table."""
import numpy as np

from matrix_als import fit

ratings = np.array([[1., 2., np.nan], [2., np.nan, 6.], [3., 6., 9.]])
model = fit(ratings, rank=1, regularization=0.0001, iterations=40, seed=42)
missing = np.isnan(ratings)
completed = ratings.copy()
completed[missing] = model.predict(*np.nonzero(missing))
print("Completed table:")
print(completed.round(2))

u, s, vt = model.svd()
print("Fitted singular values:", s.round(3))
np.testing.assert_allclose((u * s) @ vt, model.rows @ model.columns.T)
