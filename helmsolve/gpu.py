"""The data, the fused misfit and gradient, and the adjoint product of
:class:`~helmsolve.Helmholtz` on the GPU (``solver="cudss"``): every step on the device,
in double precision.

Per sample and frequency: the matrix values ``DEL + (omega^2 c m)[row] B`` on the fixed
pattern, a cuDSS factorization of ``A`` and one solve of all sources' right-hand sides, the
data ``R U``, the residual, a factorization of ``A^H`` (same pattern, permuted conjugate
values) and one solve of the adjoint right-hand sides, and the contraction of
:mod:`helmsolve.operator`. Samples run one after another on one planned solver (batching
several models in one cuDSS call gave no speed-up on a 240 x 240 grid).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from helmsolve.solvers.cudss import CudssSystem


def _csr(mat, device):
    mat = mat.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(mat.indptr.astype(np.int64)),
                                   torch.from_numpy(mat.indices.astype(np.int64)),
                                   torch.from_numpy(mat.data.astype(complex)),
                                   size=mat.shape).to(device)


class GpuMisfit:
    """Device copies of an operator's matrices and one :class:`CudssSystem`."""

    def __init__(self, op, device="cuda") -> None:
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        dev = torch.device(device)
        self.device, self.data_shape = dev, op.data_shape
        first = op.mats[0]
        self.system = CudssSystem(first.indptr, first.indices, op.data_shape[2], dev)
        self.rows = torch.from_numpy(first.rows).to(dev)
        self.mass = torch.from_numpy(first.mass_values).to(dev)
        self.B = torch.sparse_csr_tensor(torch.from_numpy(first.indptr.astype(np.int64)),
                                         torch.from_numpy(first.indices.astype(np.int64)),
                                         torch.from_numpy(first.mass_values.astype(complex)),
                                         size=first.shape).to(dev)
        self.R = _csr(op.R, dev)
        self.RT = _csr(op.R.T, dev)
        self.lap = [torch.from_numpy(mt.del_values).to(dev) for mt in op.mats]
        self.cw = [torch.from_numpy(mt.omega2 * mt.c).to(dev) for mt in op.mats]
        self.S = torch.from_numpy(op.S).to(dev)
        self.weights = [float(w) for w in op.weights]

    def _values(self, f: int, m: torch.Tensor) -> torch.Tensor:
        return self.lap[f] + (self.cw[f] * m)[self.rows] * self.mass

    def _forward(self, f: int, m: torch.Tensor):
        vals = self._values(f, m)
        u = self.system.solve(vals, self.S).mul_(self.weights[f])
        return vals, u, self.R @ u

    def _contract(self, f: int, lam: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``-Re omega^2 c sum_s conj(lam) (B u)`` ``(Ne,)``."""
        return -(torch.einsum("ij,ij->i", lam.conj(), self.B @ u) * self.cw[f]).real

    def wavefields(self, m: np.ndarray, f: int) -> torch.Tensor:
        """``(Ne, n_src)`` wavefields at one model and frequency index."""
        return self._forward(f, torch.from_numpy(m).to(self.device))[1]

    def data(self, m: np.ndarray, fields: bool = False):
        out = np.empty((m.shape[0],) + self.data_shape, complex)
        kept = {}
        for b in range(m.shape[0]):
            mt = torch.from_numpy(m[b]).to(self.device)
            for f in range(len(self.lap)):
                _, u, d = self._forward(f, mt)
                out[b, f] = d.cpu().numpy()
                if fields:
                    kept[b, f] = u
        return (out, kept) if fields else out

    def misfit(self, m: np.ndarray, obs: np.ndarray, sd: np.ndarray, grad: bool):
        B = m.shape[0]
        obs_t = torch.from_numpy(np.array(obs, complex)).to(self.device)
        sd_t = torch.from_numpy(np.array(sd, float)).to(self.device)
        values, data = np.zeros(B), np.empty((B,) + self.data_shape, complex)
        grads = np.zeros(m.shape) if grad else None
        for b in range(B):
            mt = torch.from_numpy(m[b]).to(self.device)
            g = torch.zeros_like(mt) if grad else None
            for f in range(len(self.lap)):
                vals, u, d = self._forward(f, mt)
                res = (d - obs_t[f]) / sd_t[f]
                values[b] += 0.5 * float((res.real ** 2 + res.imag ** 2).sum())
                data[b, f] = d.cpu().numpy()
                if grad:
                    lam = self.system.solve_adjoint(vals, self.RT @ (res / sd_t[f]))
                    g += self._contract(f, lam, u)
            if grad:
                grads[b] = g.cpu().numpy()
        return values, grads, data

    def vjp(self, m: np.ndarray, V: np.ndarray, fields: dict | None = None) -> np.ndarray:
        """``J^T V`` for the complex cotangent ``V`` ``(B, *data_shape)``; ``fields`` from
        :meth:`data` saves the forward solves."""
        out = np.zeros(m.shape)
        for b in range(m.shape[0]):
            mt = torch.from_numpy(m[b]).to(self.device)
            g = torch.zeros_like(mt)
            for f in range(len(self.lap)):
                if fields is None:
                    vals, u, _ = self._forward(f, mt)
                else:
                    vals, u = self._values(f, mt), fields[b, f]
                rhs = torch.from_numpy(np.array(V[b, f], complex)).to(self.device)
                g += self._contract(f, self.system.solve_adjoint(vals, self.RT @ rhs), u)
            out[b] = g.cpu().numpy()
        return out
