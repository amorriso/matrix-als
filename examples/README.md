# Running the examples

Install the checkout with `python -m pip install .` as described in the
[main README](../README.md). Run the following commands from the repository
root. Each script builds its own data from a fixed seed or literal table.
No downloaded dataset or service is required.

## Fill gaps in a small table

```bash
python examples/complete_matrix.py
```

[complete_matrix.py](complete_matrix.py) starts with seven observations from
a 3 by 3 table. It fits rank one, copies the input and fills the two NaNs with
predictions. The displayed table rounds to rows [1, 2, 3], [2, 4, 6] and
[3, 6, 9]. It then verifies that the SVD reconstructs the fitted product.
Try increasing the ridge strength to see how much the estimates shrink.

## Evaluate a collaborative filter and recommend unseen items

```bash
python examples/recommend.py
```

[recommend.py](recommend.py) creates 300 users and 200 items with four
underlying factors, then draws 15,000 distinct noisy scores. It fits on
12,000 scores and predicts the other 3,000 without allocating a dense ratings
matrix. On the example seed, held-out RMSE rounds to 0.116, compared with
1.986 when every prediction is the training mean. The last line shows the
five highest-scoring candidates for user zero after excluding their training
items. These numbers describe the synthetic example. With real data, choose
a split that reflects when ratings become available.

To adapt the script, replace the generated triples with your mapped user IDs,
item IDs and numeric observations. For implicit feedback, events like clicks
or purchases can be numeric signals. Decide whether missing interactions are
unknown or sampled negatives before training, since this example uses squared
error and treats each supplied value as a target. Keep the same ID mapping for
held-out pairs and serving predictions. Compare ranks on a validation split, then evaluate
the chosen settings on a separate test split.

## Measure thread scaling

```bash
python examples/benchmark.py --threads 1 2 4 --repeats 3
```

[benchmark.py](benchmark.py) samples 300,000 rating triples with replacement
from an 8,000 by 4,000 matrix. Each timed fit starts from the same seed, uses
16 factors and performs five sweeps. The script prints median elapsed wall
time for each requested worker count. Timing includes input validation,
grouping, initialization, thread creation and all updates. Data generation and
the prediction agreement check run outside the timer.

Run on an otherwise idle machine. Divide the one-worker median by the
multi-worker median to obtain speedup. If a production job already trains
several models concurrently, vary the worker count per fit to find the best
overall throughput.
