"""The kernels of :class:`~helmsolve.Helmholtz` on the CPU (numpy and SciPy), for the
SuperLU and PARDISO solvers.

A backend holds the operator's arrays in the solver's order (SuperLU's nested dissection,
or the matrix's own order for PARDISO) and in the operator's precision, and offers the steps
:mod:`helmsolve.operator` composes: the matrix values of a model, its factorization into a
slot, solves, the sources of a block of shots, sampling at the receivers and its transpose,
and the gradient's contraction. Vectors over the grid stay in the solver's order inside a
call; :meth:`CpuBackend.out` puts a gradient or a wavefield back in the grid's order.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from helmsolve.solvers.pardiso import Pardiso
from helmsolve.solvers.superlu import SuperLU


class CpuBackend:
    """``op``'s arrays on the CPU for ``op.solver`` (``"superlu"`` or ``"pardiso"``)."""

    def __init__(self, op) -> None:
        first = op.mats[0]
        self.solver = (SuperLU(first) if op.solver == "superlu"
                       else Pardiso(first, op.threads))
        order = self.solver.order
        self.order = order
        self.complex, self.work = op.dtypes
        self.real = np.finfo(self.complex).dtype
        self.mats, self.weights = op.mats, op.weights
        S, R = op.inject.tocsr(), op.R
        mass = sp.csr_matrix((first.mass_values, first.indices, first.indptr), shape=first.shape)
        cw = [mt.omega2 * mt.c for mt in op.mats]
        if order is not None:
            S, R, mass = S[order], R[:, order], mass[order][:, order]
            cw = [v[order] for v in cw]
        self.S = S.tocsc()
        self.R = R.tocsr().astype(self.complex)
        self.RT = self.R.T.tocsr()
        self.B = mass.tocsr().astype(self.real)
        self.cw = [v.astype(self.complex) for v in cw]
        self.n = first.shape[0]

    def values(self, f: int, m: np.ndarray) -> np.ndarray:
        """``A(m)``'s values on the pattern (complex128)."""
        return self.mats[f].values(m)

    def factorize(self, values: np.ndarray, slot) -> None:
        self.solver.factorize(values, self.work, slot)

    def release(self, slot) -> None:
        self.solver.release(slot)

    def operator(self, values: np.ndarray):
        """``(x, adjoint) -> A x`` or ``A^H x`` in the backend's precision and order."""
        A = self.solver.matrix(values, self.complex)
        AH = []

        def apply(x, adjoint=False):
            if not adjoint:
                return A @ x
            if not AH:
                AH.append(A.conj().T.tocsr())
            return AH[0] @ x
        return apply

    def solve(self, slot, rhs: np.ndarray, adjoint: bool = False) -> np.ndarray:
        x = slot.factor.solve(np.asarray(rhs, self.work), adjoint)
        return np.asarray(x, self.complex)

    def sources(self, f: int, cols: slice) -> np.ndarray:
        """``w(f) S[:, cols]``, dense ``(Ne, j)``."""
        return (self.S[:, cols].toarray() * self.weights[f]).astype(self.complex)

    def record(self, u: np.ndarray) -> np.ndarray:
        return self.R @ u

    def spread(self, r: np.ndarray) -> np.ndarray:
        return self.RT @ np.asarray(r, self.complex)

    def contract(self, f: int, lam: np.ndarray, u: np.ndarray) -> np.ndarray:
        """``-Re omega^2 c sum_s conj(lam) (B u)`` ``(Ne,)``."""
        return -np.real(self.cw[f] * np.einsum("ij,ij->i", lam.conj(), self.B @ u))

    def linear_source(self, f: int, u: np.ndarray, dm: np.ndarray) -> np.ndarray:
        """``-dA[dm] u = -omega^2 c (B u) dm``, for ``dm`` from :meth:`model`."""
        return -(self.cw[f] * dm)[:, None] * (self.B @ u)

    def linear_source_adjoint(self, f: int, lam: np.ndarray, dm: np.ndarray) -> np.ndarray:
        """``-dA[dm]^H lam = -B (conj(omega^2 c) dm lam)`` (``B`` is real and symmetric)."""
        return -(self.B @ (np.conj(self.cw[f] * dm)[:, None] * lam))

    @staticmethod
    def prepare(m: np.ndarray) -> np.ndarray:
        """A model ``(Ne,)`` (grid order) as :meth:`values` takes it."""
        return np.asarray(m, np.float64)

    def model(self, m: np.ndarray) -> np.ndarray:
        """A model-sized vector (``(Ne,)``, grid order) in the backend's order."""
        m = np.asarray(m, self.real)
        return m if self.order is None else m[self.order]

    @staticmethod
    def adopt(x) -> np.ndarray:
        """A kept wavefield, as this backend uses it."""
        return x

    def array(self, x) -> np.ndarray:
        return np.asarray(x, self.complex)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.n)

    @staticmethod
    def norm(x) -> float:
        return float(np.linalg.norm(x))

    @staticmethod
    def sumsq(x) -> float:
        return float(np.sum(x.real.astype(float) ** 2 + x.imag.astype(float) ** 2))

    @staticmethod
    def concat(blocks: list) -> np.ndarray:
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)

    def out(self, x) -> np.ndarray:
        """``(Ne,)`` or ``(Ne, j)`` back in the grid's order, as numpy."""
        if self.order is None:
            return x
        y = np.empty_like(x)
        y[self.order] = x
        return y

    @staticmethod
    def host(x) -> np.ndarray:
        return x

    def close(self) -> None:
        self.solver.close()
