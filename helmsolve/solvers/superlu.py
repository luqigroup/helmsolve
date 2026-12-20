"""Sparse LU on the CPU (SuperLU through SciPy).

The unknowns are ordered by geometric nested dissection (:mod:`helmsolve.ordering`), the
same order for rows and columns, and SuperLU keeps that order and pivots on the diagonal
unless an entry below is ten times larger. Against SciPy's best ordering on these
grids, minimum degree on ``A^T + A``, it factors the 240 x 240 lens grid about 1.5 times as
fast and a 37 x 37 x 37 grid about 3.4 times as fast with a third fewer nonzeros. The
adjoint solve ``A^-H b`` factors ``A^H`` itself, which lives
on ``A``'s symmetric pattern with permuted and conjugated values, rather than solving with
``A``'s factors transposed: SuperLU's transposed solve is twice as slow as its forward
solve, and with the factors of ``A`` freed first the memory is the same. SuperLU releases the
GIL while it factors and solves, so threads over models and frequencies run in parallel, up
to the memory bandwidth the triangular solves need.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from helmsolve.ordering import nested_dissection


class SuperLUFactor:
    """The LU factors of ``P A P^T`` for the order ``P`` of :func:`ordered_pattern`;
    ``solve(b)`` takes ``(n,)`` or ``(n, k)`` and returns ``A^-1 b``."""

    def __init__(self, A: sp.csc_matrix, order: np.ndarray) -> None:
        self._lu = spla.splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.1,
                             options=dict(SymmetricMode=True))
        self.order = order
        self.nnz = int(self._lu.L.nnz + self._lu.U.nnz)

    def solve(self, b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, complex)
        x = np.empty_like(b)
        x[self.order] = self._lu.solve(b[self.order])
        return x


def ordered_pattern(mat):
    """``(order, indptr, indices, take)``: the nested-dissection order of ``mat``'s grid,
    and the CSC pattern of ``P A P^T`` with its values ``values[take]``, computed once per
    matrix."""
    if getattr(mat, "_ordered", None) is None:
        order = nested_dissection(mat.grid.ne)
        tag = sp.csr_matrix((np.arange(1, mat.nnz + 1, dtype=float), mat.indices, mat.indptr),
                            shape=mat.shape)
        perm = tag[order][:, order].tocsc()
        perm.sort_indices()
        mat._ordered = (order, perm.indptr, perm.indices, perm.data.astype(np.int64) - 1)
    return mat._ordered


def factorize(mat, values: np.ndarray, adjoint: bool = False) -> SuperLUFactor:
    """Factors of ``A`` (or ``A^H``) whose values on ``mat``'s symmetric CSR pattern
    (:class:`helmsolve.assembly.HelmholtzMatrix`) are ``values``; ``A^H`` takes the values
    ``conj(values[transpose])`` on the same pattern."""
    order, indptr, indices, take = ordered_pattern(mat)
    data = np.conj(values[mat.transpose][take]) if adjoint else values[take]
    return SuperLUFactor(sp.csc_matrix((data, indices, indptr), shape=mat.shape), order)
