"""Compare end-to-end fit times using the same sparse observations and seed."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np

from matrix_als import fit_observed

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()
rng = np.random.default_rng(42)
shape = (8000, 4000)
rows = rng.integers(shape[0], size=300000)
cols = rng.integers(shape[1], size=rows.size)
values = rng.normal(size=rows.size)
reference = None
for threads in args.threads:
    times = []
    for _ in range(args.repeats):
        start = perf_counter()
        model = fit_observed(rows, cols, values, shape=shape, rank=16,
                             iterations=5, threads=threads, seed=1)
        times.append(perf_counter() - start)
        predictions = model.predict(rows[:1000], cols[:1000])
        if reference is None:
            reference = predictions
        np.testing.assert_allclose(predictions, reference, atol=1e-12, rtol=1e-12)
    print(f"{threads} thread(s): median {median(times):.3f}s over {len(times)} fits")
