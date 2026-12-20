"""Sparse LU on the CPU with SuperLU (through SciPy), in single or double precision.

The unknowns are ordered by geometric nested dissection (:mod:`helmsolve.ordering`), the
same order for rows and columns, and SuperLU keeps that order and pivots on the diagonal
unless an entry below is ten times larger. Against SciPy's best ordering on these grids,
minimum degree on ``A^T + A``, it factors the 240 x 240 lens grid about 1.5 times as fast
and a 37 x 37 x 37 grid about 3.4 times as fast, with a third fewer nonzeros (double
precision). The CPU backend keeps its vectors in this order (:mod:`helmsolve.cpu`), so a
solve copies nothing. The adjoint solve ``A^-H b`` uses ``A``'s factors (SuperLU's
conjugate-transposed solve, two to three times the time of a forward solve), so a gradient
costs one factorization. SuperLU releases the GIL while it factors and solves, so threads
over models and frequencies run in parallel; one factorization runs on one core
(:mod:`helmsolve.solvers.pardiso` runs one on many).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from helmsolve.ordering import nested_dissection


class SuperLUFactor:
    """SuperLU's factors of ``P A P^T``; :meth:`solve` takes ``(n,)`` or ``(n, k)`` in the
    order ``P`` and in the factors' precision."""

    def __init__(self, A: sp.csc_matrix) -> None:
        self._lu = spla.splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.1,
                             options=dict(SymmetricMode=True))
        self.nnz = int(self._lu.L.nnz + self._lu.U.nnz)

    def solve(self, b: np.ndarray, adjoint: bool = False) -> np.ndarray:
        """``A^-1 b``, or ``A^-H b`` with ``adjoint``."""
        return self._lu.solve(b, trans="H" if adjoint else "N")


class SuperLU:
    """The nested-dissection order of a :class:`~helmsolve.assembly.HelmholtzMatrix`'s
    grid and the CSC pattern of ``P A P^T``, computed once and shared by every frequency
    and thread.

    Attributes:
        order: ``(Ne,)``, the elimination order (row ``i`` of ``P A P^T`` is row
            ``order[i]`` of ``A``).
    """

    def __init__(self, mat) -> None:
        self.order = nested_dissection(mat.grid.ne)
        tag = sp.csr_matrix((np.arange(1, mat.nnz + 1, dtype=float), mat.indices, mat.indptr),
                            shape=mat.shape)
        perm = tag[self.order][:, self.order].tocsc()
        perm.sort_indices()
        self.indptr, self.indices = perm.indptr, perm.indices
        self.take = perm.data.astype(np.int64) - 1
        self.shape = mat.shape

    def matrix(self, values: np.ndarray, dtype) -> sp.csc_matrix:
        """``P A P^T`` (CSC) in ``dtype`` for ``A``'s values on its CSR pattern."""
        return sp.csc_matrix((np.asarray(values[self.take], dtype), self.indices, self.indptr),
                             shape=self.shape)

    def factorize(self, values: np.ndarray, dtype, slot) -> None:
        """Factors of ``A`` in ``dtype`` into ``slot.factor`` (the old ones freed first)."""
        slot.factor = None
        slot.factor = SuperLUFactor(self.matrix(values, dtype))

    def release(self, slot) -> None:
        """Free ``slot``'s factors."""
        slot.factor = None

    def close(self) -> None:
        pass
