"""Sparse LU on the CPU with Intel MKL PARDISO (through ``pydiso``), threaded, in single or
double precision.

PARDISO orders the unknowns by its own nested dissection (METIS) and factors with
supernodes on several cores. The pattern is structurally symmetric (matrix type 3), so its
symbolic analysis is done once per slot and every new model only refactors the values. The
adjoint solve uses ``A``'s factors through PARDISO's transposed solve, ``A^-H b =
conj(A^-T conj(b))``, at the cost of a forward solve. Measured on this repository's
workstation (8 cores) for 175,616 unknowns in 3-D: factorization 2.7 s in single precision
and 6.9 s in double on 8 threads, 11.9 s and 22.8 s on one.

PARDISO pivots within the diagonal blocks of its supernodes and perturbs a pivot that is too
small rather than exchanging rows; a solve with perturbed pivots is less accurate, which the
operator's ``refine`` steps correct. ``threads`` sets MKL PARDISO's threads for the process.

**Install**: ``pip install pydiso`` (it brings MKL), or, to leave the environment as it is,
``pip install --no-deps --ignore-installed --prefix <folder> pydiso mkl intel-openmp tbb
tcmlib umf intel-cmplr-lib-ur`` and set ``HELMSOLVE_CPULIBS`` to that prefix's
``site-packages`` folder.
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np
import scipy.sparse as sp

_LOCK = threading.Lock()
_MKL = None


def _pydiso():
    """``pydiso.mkl_solver``, imported once (from ``HELMSOLVE_CPULIBS`` if set)."""
    global _MKL
    with _LOCK:
        if _MKL is None:
            root = os.path.expanduser(os.environ.get("HELMSOLVE_CPULIBS", ""))
            if root and os.path.isdir(root) and root not in sys.path:
                sys.path.insert(0, root)
            try:
                from pydiso import mkl_solver
            except ImportError as err:
                raise ImportError("solver='pardiso' needs pydiso and MKL; see "
                                  "helmsolve/solvers/pardiso.py") from err
            _MKL = mkl_solver
    return _MKL


class PardisoFactor:
    """A PARDISO handle holding one numeric factorization."""

    def __init__(self, handle, dtype) -> None:
        self.handle, self.dtype = handle, np.dtype(dtype)

    def solve(self, b: np.ndarray, adjoint: bool = False) -> np.ndarray:
        """``A^-1 b``, or ``A^-H b`` with ``adjoint``, for ``b`` in the factors' precision."""
        if adjoint:
            return np.conj(self.handle.solve(np.conj(b), transpose=True))
        return self.handle.solve(b)


class Pardiso:
    """PARDISO for a :class:`~helmsolve.assembly.HelmholtzMatrix`'s CSR pattern, in the
    matrix's own order (``order`` is ``None``); one handle per slot."""

    order = None

    def __init__(self, mat, threads: int | None = None) -> None:
        mkl = _pydiso()
        if threads is not None:
            mkl.set_mkl_pardiso_threads(int(threads))
        self.indptr, self.indices, self.shape = mat.indptr, mat.indices, mat.shape

    def matrix(self, values: np.ndarray, dtype) -> sp.csr_matrix:
        """``A`` (CSR) in ``dtype``."""
        return sp.csr_matrix((np.asarray(values, dtype), self.indices, self.indptr),
                             shape=self.shape)

    def factorize(self, values: np.ndarray, dtype, slot) -> None:
        """Factors of ``A`` in ``dtype`` into ``slot.factor``, refactoring the slot's handle
        when it has one of this precision."""
        A = self.matrix(values, dtype)
        if slot.factor is not None and slot.factor.dtype == A.dtype:
            slot.factor.handle.refactor(A)
            return
        slot.factor = None
        handle = _pydiso().MKLPardisoSolver(A, matrix_type="complex_structurally_symmetric",
                                            factor=True)
        slot.factor = PardisoFactor(handle, A.dtype)

    def release(self, slot) -> None:
        """Free the slot's factors (PARDISO's phase 0) and keep its handle, whose analysis
        serves the slot's next model."""
        factor = slot.factor
        if factor is None:
            return
        h = factor.handle
        dummy = np.empty((1, 1), dtype=h._data_dtype)
        error = h._handle.call_pardiso(0, h._data, h._indptr, h._indices, dummy, dummy)
        if error:
            raise RuntimeError(f"PARDISO could not free its factors (error {error})")
        h._factored = False

    def close(self) -> None:
        """Nothing to do: a handle frees its factors when its slot drops it."""
