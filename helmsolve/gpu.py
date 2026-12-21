"""The kernels of :class:`~helmsolve.Helmholtz` on one GPU (torch and cuDSS), the same steps
as :mod:`helmsolve.cpu` with every array on the device: the matrix values ``DEL + (omega^2
c m)[row] B`` on the fixed pattern, a cuDSS factorization into a slot, the solves, the
sources, sampling at the receivers and its transpose, and the gradient's contraction. The
vectors stay in the grid's order (cuDSS orders the unknowns itself).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from helmsolve.assembly import transpose_permutation
from helmsolve.solvers.cudss import Cudss

_TORCH = {np.dtype(np.complex64): torch.complex64, np.dtype(np.complex128): torch.complex128}


def _csr(indptr, indices, data, shape, device, dtype) -> torch.Tensor:
    return torch.sparse_csr_tensor(torch.from_numpy(np.asarray(indptr, np.int64)),
                                   torch.from_numpy(np.asarray(indices, np.int64)),
                                   torch.from_numpy(np.asarray(data)).to(dtype),
                                   size=shape).to(device)


class GpuBackend:
    """``op``'s arrays on ``device`` for cuDSS."""

    def __init__(self, op, device="cuda") -> None:
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        dev = self.device = torch.device(device)
        first = op.mats[0]
        self.complex, self.work = (_TORCH[np.dtype(t)] for t in op.dtypes)
        self.real = torch.empty(0, dtype=self.complex).real.dtype
        self.solver = Cudss(first, op.block, dev, op.gpu_memory == "hybrid")
        self.indptr = torch.from_numpy(first.indptr.astype(np.int64)).to(dev)
        self.indices = torch.from_numpy(first.indices.astype(np.int64)).to(dev)
        self.rows = torch.from_numpy(first.rows).to(dev)
        self.perm = torch.from_numpy(transpose_permutation(first.indptr, first.indices)).to(dev)
        self.mass = torch.from_numpy(first.mass_values).to(dev, self.real)
        self.lap = [torch.from_numpy(mt.del_values).to(dev, self.complex) for mt in op.mats]
        self.cw = [torch.from_numpy(mt.omega2 * mt.c).to(dev, self.complex) for mt in op.mats]
        self.B = _csr(first.indptr, first.indices, first.mass_values, first.shape, dev,
                      self.complex)
        self.R = _csr(op.R.indptr, op.R.indices, op.R.data, op.R.shape, dev, self.complex)
        RT = op.R.T.tocsr()
        self.RT = _csr(RT.indptr, RT.indices, RT.data, RT.shape, dev, self.complex)
        S = op.inject.tocsc()
        self.s_ptr = S.indptr
        self.s_rows = torch.from_numpy(S.indices.astype(np.int64)).to(dev)
        self.s_cols = torch.from_numpy(np.repeat(np.arange(S.shape[1]), np.diff(S.indptr))).to(dev)
        self.s_vals = torch.from_numpy(S.data).to(dev, self.complex)
        self.weights = [float(w) for w in op.weights]
        self.n, self.shape = first.shape[0], first.shape

    def values(self, f: int, m: torch.Tensor) -> torch.Tensor:
        return self.lap[f] + (self.cw[f] * m)[self.rows] * self.mass

    def factorize(self, values: torch.Tensor, slot) -> None:
        self.solver.factorize(values, self.work, slot)

    def release(self, slot) -> None:
        self.solver.release(slot)

    def operator(self, values: torch.Tensor):
        """``(x, adjoint) -> A x`` or ``A^H x``."""
        A = torch.sparse_csr_tensor(self.indptr, self.indices, values, size=self.shape)
        AH = []

        def apply(x, adjoint=False):
            if not adjoint:
                return A @ x
            if not AH:
                AH.append(torch.sparse_csr_tensor(self.indptr, self.indices,
                                                  values[self.perm].conj(), size=self.shape))
            return AH[0] @ x
        return apply

    def solve(self, slot, rhs: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        return slot.factor.solve(rhs.to(self.work), adjoint).to(self.complex)

    def sources(self, f: int, cols: slice) -> torch.Tensor:
        """``w(f) S[:, cols]``, dense ``(Ne, j)``."""
        a, b = self.s_ptr[cols.start], self.s_ptr[cols.stop]
        out = torch.zeros(self.n, cols.stop - cols.start, dtype=self.complex,
                          device=self.device)
        out[self.s_rows[a:b], self.s_cols[a:b] - cols.start] = self.s_vals[a:b]
        return out.mul_(self.weights[f])

    def record(self, u: torch.Tensor) -> torch.Tensor:
        return self.R @ u

    def spread(self, r: torch.Tensor) -> torch.Tensor:
        return self.RT @ r.to(self.complex)

    def contract(self, f: int, lam: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``-Re omega^2 c sum_s conj(lam) (B u)`` ``(Ne,)``."""
        return -(torch.einsum("ij,ij->i", lam.conj(), self.B @ u) * self.cw[f]).real

    def linear_source(self, f: int, u: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
        """``-dA[dm] u = -omega^2 c (B u) dm``."""
        return -(self.cw[f] * dm)[:, None] * (self.B @ u)

    def linear_source_adjoint(self, f: int, lam: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
        """``-dA[dm]^H lam = -B (conj(omega^2 c) dm lam)`` (``B`` is real and symmetric)."""
        return -(self.B @ ((self.cw[f] * dm).conj().resolve_conj()[:, None] * lam))

    def model(self, m: np.ndarray) -> torch.Tensor:
        """A model-sized vector on the device."""
        return torch.from_numpy(np.asarray(m, np.float64)).to(self.device, self.real)

    prepare = model

    def adopt(self, x: torch.Tensor) -> torch.Tensor:
        """A kept wavefield, on this device."""
        return x.to(self.device)

    def array(self, x) -> torch.Tensor:
        return torch.from_numpy(np.array(x)).to(self.device, self.complex)

    def zeros(self) -> torch.Tensor:
        return torch.zeros(self.n, dtype=torch.float64, device=self.device)

    @staticmethod
    def norm(x) -> float:
        return float(torch.linalg.vector_norm(x))

    @staticmethod
    def sumsq(x) -> float:
        return float((x.real.double() ** 2 + x.imag.double() ** 2).sum())

    @staticmethod
    def concat(blocks: list) -> torch.Tensor:
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)

    @staticmethod
    def out(x: torch.Tensor) -> np.ndarray:
        return x.cpu().numpy()

    @staticmethod
    def host(x: torch.Tensor) -> np.ndarray:
        return x.cpu().numpy()

    def close(self) -> None:
        self.solver.close()
