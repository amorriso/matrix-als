# matrix-als

**Learn what someone might love from what they watch, click, buy or rate.**

The Netflix Prize put this challenge on the map. Launched in October 2006,
the competition asked teams to predict movie ratings from a sparse history:
about 480,000 viewers, 17,770 movies and 100 million ratings. Even at that
scale, each viewer had rated only a tiny fraction of the catalogue. How can
those few signals tell you what someone might think of a movie they have never
seen?

`matrix-als` learns a compact vector for every user and every movie. A user’s
ratings or interactions reveal the kinds of movies they tend to like. Movies
with similar response patterns end up near one another in the learned space. The model uses
those vectors to estimate a user’s rating for an unseen movie, or to find
movies and users with similar preferences.

This is collaborative filtering: discover shared patterns across many
incomplete histories, then use those patterns to make useful predictions.
The Netflix Prize used explicit star ratings. The same factorization can also
learn from implicit feedback such as views, clicks, purchases or listens, once
those events are represented as numeric preference signals. It applies to
products, books, music and any catalogue where each person touches only a
small part of what is available.

Pass a small table with gaps directly, or train from arrays of observed
coordinates when the user-by-item table would be too large to allocate. The
solver runs in compiled Cython and can update independent users or items on
multiple CPU threads.

## Complete your first matrix

In this table each row is a different multiple of the same pattern. Two
entries are unknown. Fit one latent factor and ask for just those entries.

```python
import numpy as np
from matrix_als import fit

ratings = np.array([[1., 2., np.nan],
                    [2., np.nan, 6.],
                    [3., 6., 9.]])
model = fit(ratings, rank=1, regularization=0.0001, iterations=40, seed=42)
print(model.predict([0, 1], [2, 1]).round(2))
# [3. 4.]
```

From a fresh checkout, install the package as described below, then run
`python examples/complete_matrix.py` to fill a copy of the table and inspect
its fitted singular values.

## Install from the repository

Use Python 3.10 or later and a C compiler compatible with your Python
installation. From a shell with access to the repository, run the following.

```bash
git clone git@github.com:amorriso/matrix-als.git
cd matrix-als
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate` and use the Microsoft C++
Build Tools for CPython. Pip uses an isolated build environment with Cython
and setuptools to compile the extension. NumPy is the runtime dependency.
For development, use `python -m pip install -e .` and rerun that command after
editing the Cython kernel.

## Work with sparse observations

Keep a stable mapping from your user and item IDs to integer indices starting
at zero. Save the mapping alongside the factors if you will score new pairs
later. The shape tells the model how many IDs there are on each axis.

```python
from matrix_als import fit_observed

model = fit_observed(
    rows=[0, 0, 1, 1, 2, 2],
    columns=[1, 2, 0, 2, 0, 1],
    values=[4., 0., 2., 3., 1., 5.],
    shape=(3, 3),
    rank=2,
    regularization=0.05,
    iterations=20,
    threads=4,
    seed=17,
)
score = model.predict(0, 0)
scores_for_user_1 = model.predict(1, [0, 1, 2])
```

Triples may arrive in any order. Each repeated coordinate contributes one
more observation to the objective. For a SciPy sparse matrix, use
`coo = ratings.tocoo()` and pass `coo.row, coo.col, coo.data` with
`shape=coo.shape`. Explicitly stored zeros participate in the fit. An empty
row or column gets a zero factor and scores zero. Applications with new
users or items may want to supply their own cold-start ranking.

## Choose the fit

Both entry points accept the same keyword options.

| Option | Default | Effect |
| --- | --- | --- |
| `rank` | required | Number of latent factors, from 1 to the smaller matrix dimension. |
| `regularization` | `0.05` | Positive ridge strength per observation. Larger values shrink factors more strongly. |
| `iterations` | `15` | Number of full row and column update sweeps. |
| `threads` | `None` | Worker limit. The default uses CPU affinity where available, otherwise OS CPU count. Small problems run serially. |
| `seed` | `None` | Set an integer seed to repeat the random initialization. |

`fit` accepts a two-dimensional real numeric array with missing entries
marked by NaN. `fit_observed` accepts three equally sized one-dimensional
arrays and an explicit shape. Provide at least one observed rating. Observed
values must be finite. Predicting all items creates a score for each candidate,
so score large catalogs in batches.

For explicit rating prediction, split observed pairs into training and validation
sets before choosing the rank, ridge strength and sweep count. For implicit
feedback, an event is evidence of engagement, not a stated rating. The current
solver can fit numeric event signals, such as interaction counts or positive
values with sampled non-events encoded as zero. This is a basic numeric ALS
objective. It does not implement confidence-weighted implicit ALS, where
unobserved pairs receive a lower confidence instead of being treated as
ordinary zero targets. Validate implicit recommendations with a ranking metric
such as recall at K or NDCG. The
[recommendation example](examples/recommend.py) evaluates held-out RMSE
against a mean-rating baseline, then ranks unseen items for one user.

## What the factors represent

For numeric observation triples `(i, j, value)`, the prediction is the dot
product of `model.rows[i]` and `model.columns[j]`. Fitting minimizes the following
objective by alternately solving ridge regressions for each row and column.

```text
sum over ratings (value - dot(row[i], column[j]))²
+ regularization * sum over rows    count[i] * ||row[i]||²
+ regularization * sum over columns count[j] * ||column[j]||²
```

The count-weighted penalty follows the original ALS implementation. Factors
and predictions use float64. Predictions can fall outside the training rating
scale. To reconstruct a small fitted table, use `model.rows @ model.columns.T`.
To get orthonormal singular vectors and singular values of that fitted table,
call `u, s, vt = model.svd()`. This computes QR decompositions of the two
factor matrices and an SVD of their small central product. Fitted scores can
differ from observed ratings. To fill only gaps in the input, assign the
predictions only at missing coordinates as in the first example.

## CPU and memory use

The sparse path groups observations once along each axis. The Cython kernel
accumulates the lower triangle of the regularized normal equations and solves
each system by Cholesky factorization. Worker threads release the Python GIL,
own their solve buffers, and write disjoint factor rows. Each half-sweep
finishes before the next begins. This training kernel uses native threads
without an OpenMP build dependency.

For M ratings, U rows, I columns, rank K and T workers, working storage scales
as O(M + (U + I)K + TK²). Each sweep costs O(MK² + (U + I)K³) in the worst
case. The dense entry point additionally scans the supplied table. Higher
rank increases solve cost quickly. For ill-conditioned data, scale the
observations or increase regularization if a solve reports numerical failure.

Measure on your own sparsity pattern and hardware. In one Linux run with
300,000 synthetic ratings, rank 16 and five sweeps, the median end-to-end fit
over three runs took 0.999 s with one thread and 0.856 s with four. This
includes grouping and initialization. See the [examples guide](examples/README.md)
for the benchmark command, dataset and timing boundaries.

## Verify the checkout

```bash
python -m unittest discover -s tests -v
python examples/complete_matrix.py
python examples/recommend.py
python examples/benchmark.py --threads 1 2 4
```

The tests compare alternating updates to independent augmented least-squares
solves, check missing-entry prediction and exercise thread equivalence.
