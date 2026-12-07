from libc.math cimport sqrt, isfinite
import cython
import numpy as np


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef bint solve(const Py_ssize_t[::1] offsets, const Py_ssize_t[::1] indices,
                const double[::1] values, const double[:, ::1] fixed,
                double[:, ::1] output, double[:, ::1] gram, double[::1] rhs,
                Py_ssize_t first, Py_ssize_t stop, double reg) noexcept nogil:
    cdef Py_ssize_t entity, start, end, k, p, q, j, other, rank = fixed.shape[1]
    cdef double x, diagonal
    for entity in range(first, stop):
        start = offsets[entity]
        end = offsets[entity + 1]
        if start == end:
            continue  # output was initialized to zero
        for p in range(rank):
            rhs[p] = 0
            for q in range(p):
                gram[p, q] = 0
            gram[p, p] = reg * (end - start)
        for k in range(start, end):
            other = indices[k]
            for p in range(rank):
                x = fixed[other, p]
                rhs[p] += x * values[k]
                for q in range(p + 1):
                    gram[p, q] += x * fixed[other, q]
        # In-place Cholesky and forward substitution, then solve L.T x = y.
        for p in range(rank):
            for q in range(p):
                x = gram[p, q]
                for j in range(q):
                    x -= gram[p, j] * gram[q, j]
                gram[p, q] = x / gram[q, q]
                rhs[p] -= gram[p, q] * rhs[q]
            diagonal = gram[p, p]
            for j in range(p):
                diagonal -= gram[p, j] * gram[p, j]
            if diagonal <= 0 or not isfinite(diagonal):
                return False
            gram[p, p] = sqrt(diagonal)
            rhs[p] /= gram[p, p]
        for p in range(rank - 1, -1, -1):
            x = rhs[p]
            for q in range(p + 1, rank):
                x -= gram[q, p] * output[entity, q]
            output[entity, p] = x / gram[p, p]
            if not isfinite(output[entity, p]):
                return False
    return True


def update(const Py_ssize_t[::1] offsets, const Py_ssize_t[::1] indices,
           const double[::1] values, const double[:, ::1] fixed,
           double[:, ::1] output, Py_ssize_t first, Py_ssize_t stop, double reg):
    """Internal kernel. fit_observed validates and owns grouped inputs."""
    cdef Py_ssize_t rank = fixed.shape[1]
    cdef double[:, ::1] gram = np.empty((rank, rank))
    cdef double[::1] rhs = np.empty(rank)
    with nogil:
        ok = solve(offsets, indices, values, fixed, output, gram, rhs, first, stop, reg)
    if not ok:
        raise ArithmeticError("Unstable ALS solve. Rescale ratings or increase regularization.")
