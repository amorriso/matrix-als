"""Train and evaluate a collaborative filter on synthetic explicit feedback."""
import numpy as np

from matrix_als import fit_observed

rng = np.random.default_rng(42)
users, items, rank = 300, 200, 4
preferences = rng.normal(size=(users, rank))
attributes = rng.normal(size=(items, rank))
# Sample unique pairs so a test rating cannot also appear in training.
pairs = rng.choice(users * items, size=15000, replace=False)
row, col = np.divmod(pairs, items)
ratings = np.einsum("ij,ij->i", preferences[row], attributes[col])
ratings += rng.normal(scale=0.1, size=ratings.size)
train, test = slice(0, 12000), slice(12000, None)
model = fit_observed(row[train], col[train], ratings[train], shape=(users, items),
                     rank=rank, regularization=0.01, iterations=20, seed=1)
predicted = model.predict(row[test], col[test])
print(f"Held-out RMSE: {np.mean((predicted - ratings[test]) ** 2) ** 0.5:.3f}")
print(f"Training-mean baseline RMSE: {np.mean((ratings[train].mean() - ratings[test]) ** 2) ** 0.5:.3f}")

seen = col[train][row[train] == 0]
candidates = np.setdiff1d(np.arange(items), seen)
scores = model.predict(0, candidates)
print("Five unseen items for user 0:", candidates[np.argsort(scores)[-5:][::-1]])
