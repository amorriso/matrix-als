import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from operator import index

import numpy as np

from ._solver import update


def _positive(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _indices(raw, size):
    arr = np.asarray(raw)
    if arr.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    if np.any(arr < 0) or np.any(arr >= size):
        raise IndexError("index outside matrix shape")
    return arr.astype(np.intp, copy=False)


@dataclass
class Factors:
    """Row and column factor matrices, each with rank columns."""

    rows: np.ndarray
    columns: np.ndarray

    def predict(self, rows, columns):
        """Predict scores for matching or broadcastable zero-based indices."""
        r = _indices(rows, len(self.rows))
        c = _indices(columns, len(self.columns))
        return np.einsum("...i,...i->...", self.rows[r], self.columns[c])

    def svd(self):
        """Return the compact SVD of the fitted product without forming it."""
        q1, r1 = np.linalg.qr(self.rows)
        q2, r2 = np.linalg.qr(self.columns)
        u, s, vt = np.linalg.svd(r1 @ r2.T, full_matrices=False)
        return q1 @ u, s, vt @ q2.T


def _group(primary, secondary, ratings, size, workers):
    order = np.argsort(primary, kind="stable")
    offsets = np.empty(size + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(np.bincount(primary, minlength=size), out=offsets[1:])
    # Partition by rating count so popular items do not dominate a worker's chunk.
    chunks = min(size, workers * 4)
    targets = np.linspace(0, len(order), chunks + 1, dtype=np.intp)
    edges = np.unique(np.r_[0, np.searchsorted(offsets, targets), size])
    return (offsets, secondary[order], ratings[order]), list(zip(edges[:-1], edges[1:]))


def fit_observed(rows, columns, values, *, shape, rank, regularization=0.05,
                 iterations=15, threads=None, seed=None):
    """Fit explicit rating triples using count-weighted ridge regularization."""
    nrows, ncols = shape
    nrows, ncols = _positive(nrows, "nrows"), _positive(ncols, "ncols")
    rank = _positive(rank, "rank")
    iterations = _positive(iterations, "iterations")
    if rank > min(nrows, ncols):
        raise ValueError("rank exceeds matrix dimensions")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    if threads is None:
        threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(_positive(threads, "threads"), max(nrows, ncols))
    r, c = _indices(rows, nrows), _indices(columns, ncols)
    values = np.asarray(values)
    if values.dtype.kind not in "fiu":
        raise TypeError("ratings must be real numbers")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or r.shape != values.shape or c.shape != r.shape:
        raise ValueError("provide equally sized nonempty 1D rows, columns and values")
    if not np.isfinite(values).all():
        raise ValueError("observed ratings must be finite")
    # Parallel dispatch costs more than a small group of low-rank solves.
    workers = min(workers, max(1, values.size * rank * rank // 32768))
    by_row = _group(r, c, values, nrows, workers)
    by_col = _group(c, r, values, ncols, workers)
    left = np.zeros((nrows, rank))
    right = np.random.default_rng(seed).standard_normal((ncols, rank))
    right[np.diff(by_col[0][0]) == 0] = 0
    with (ThreadPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        for _ in range(iterations):
            for (group, ranges), fixed, out in ((by_row, right, left), (by_col, left, right)):
                if pool is None:
                    update(*group, fixed, out, 0, len(out), regularization)
                else:
                    futures = [pool.submit(update, *group, fixed, out, a, b, regularization)
                               for a, b in ranges]
                    for future in futures:
                        future.result()
    return Factors(left, right)


def fit(matrix, **options):
    """Fit a real 2D array with NaN marking missing entries."""
    if np.ma.isMaskedArray(matrix):
        raise TypeError("convert masked entries to NaN before fitting")
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.dtype.kind not in "fiu":
        raise ValueError("matrix must be a real numeric 2D array")
    rows, columns = np.nonzero(~np.isnan(matrix))
    return fit_observed(rows, columns, matrix[rows, columns], shape=matrix.shape, **options)
