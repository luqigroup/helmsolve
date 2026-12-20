"""Sparse LU on the CPU (SuperLU through SciPy).

The columns are ordered by minimum degree on the pattern of ``A^T + A``, the fewest fill-ins
of SciPy's orderings on these grids (5.0 million nonzeros in ``L + U`` for the 240 x 240
lens grid, against 8.2 million with COLAMD; a geometric nested dissection was within 10%),
with partial pivoting kept. The adjoint solve ``A^-H b`` factors ``A^H`` itself, which lives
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


class SuperLUFactor:
    """The LU factors of one matrix; ``solve(b)`` takes ``(n,)`` or ``(n, k)``."""

    def __init__(self, A: sp.csc_matrix) -> None:
        self._lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A")
        self.nnz = int(self._lu.L.nnz + self._lu.U.nnz)

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self._lu.solve(np.asarray(b, complex))


def factorize(mat, values: np.ndarray, adjoint: bool = False) -> SuperLUFactor:
    """Factors of ``A`` (or ``A^H``) whose values on ``mat``'s symmetric CSR pattern
    (:class:`helmsolve.assembly.HelmholtzMatrix`) are ``values``. The CSC arrays of ``A``
    are the CSR arrays with the values of ``A^T``; those of ``A^H`` take ``A``'s values
    conjugated."""
    data = np.conj(values) if adjoint else values[mat.transpose]
    return SuperLUFactor(sp.csc_matrix((data, mat.indices, mat.indptr), shape=mat.shape))
