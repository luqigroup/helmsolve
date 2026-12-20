"""The Helmholtz matrix at one frequency, in 2-D or 3-D:

    A(m) = DEL + omega^2 C diag(m) B,     omega^2 = 1e-6 (2 pi f)^2,

with ``m`` the squared slowness (s^2/km^2) on the extended grid, ``DEL`` the stretched,
line-averaged Laplacian, ``C`` the diagonal of the product of the axes' stretching factors
``gamma`` and ``B`` the spread mass (:mod:`helmsolve.stencil`). The ``1e-6`` turns km^-2 into
m^-2, as the spacing is in metres. This is the stretched operator ``sum_a (1 / gamma_a) d_a
((1 / gamma_a) d_a) + omega^2 m`` multiplied by ``prod_a gamma_a``: along axis ``a`` the
stretched second difference of row ``i`` is ``(g_{i-1/2} u_{i-1} - (g_{i-1/2} + g_{i+1/2})
u_i + g_{i+1/2} u_{i+1}) / h^2`` with ``g = 1 / gamma_a`` at the faces, taken on each line
the stencil averages over and multiplied by the other axes' ``gamma`` on that line. In 2-D
this is the Julia reference implementation (``SVGDADMMSampler.jl``,
``src/fwi/helmholtz.jl``), which the tests match.

Only ``diag(m)`` depends on the model, so :class:`HelmholtzMatrix` stores ``DEL`` and ``B``
on one sparsity pattern (CSR, their union) and forms ``A(m)``'s values as ``DEL + (omega^2 c
m)[row] B``, ``O(nnz)`` with no new pattern; ``A`` is not symmetric inside the layers, but
its pattern is, so ``A^T`` and ``A^H`` live on the same pattern with the values permuted by
:attr:`HelmholtzMatrix.transpose` (and conjugated). Only ``DEL`` and ``C`` depend on the
frequency: the matrices of further frequencies are built with ``shared=`` the first, and
keep its pattern, mass and permutations (one copy in memory).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import scipy.sparse as sp

from helmsolve.grid import PMLGrid
from helmsolve.stencil import Stencil, stretching

PML_A0, PML_F0 = 1.79, 1.0


def omega_squared(freq: float) -> float:
    """``1e-6 (2 pi f)^2``, the squared angular frequency in the operator's units."""
    return 1e-6 * (2 * math.pi * freq) ** 2


def _second_difference(g_minus: np.ndarray, g_plus: np.ndarray, h: float) -> sp.csr_matrix:
    inv_m, inv_p = 1.0 / g_minus, 1.0 / g_plus
    n = g_minus.size
    return sp.diags([inv_m[1:], -(inv_m + inv_p), inv_p[:-1]], [-1, 0, 1], shape=(n, n),
                    format="csr") / h ** 2


def _target_diagonal(v: np.ndarray, k: int) -> sp.csr_matrix:
    """Entry ``(i, i + k)`` equal to ``v[i + k]``."""
    n = v.size
    return sp.diags([v[max(k, 0):n + min(k, 0)]], [k], shape=(n, n), format="csr")


def transpose_permutation(indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """For a CSR pattern equal to its transpose's, ``perm`` with ``(A^T).data =
    A.data[perm]`` on the same pattern."""
    n = indptr.size - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    keys = rows.astype(np.int64) * n + indices
    flipped = indices.astype(np.int64) * n + rows
    perm = np.searchsorted(keys, flipped)
    if np.any(perm >= keys.size) or not np.array_equal(keys[np.minimum(perm, keys.size - 1)],
                                                       flipped):
        raise ValueError("the pattern is not symmetric")
    return perm


def _shift(n: int, k: int) -> sp.csr_matrix:
    return sp.diags([np.ones(n - abs(k))], [k], shape=(n, n), format="csr")


def _kron(mats: list) -> sp.csr_matrix:
    """The operator on the flattened grid (``z`` fastest) acting as ``mats[a]`` on axis
    ``a``: ``kron(mats[-1], ..., mats[0])``."""
    out = mats[0]
    for mat in mats[1:]:
        out = sp.kron(mat, out, format="csr")
    return out


def _kron_vector(vecs: list) -> np.ndarray:
    """``prod_a vecs[a][i_a]`` on the flattened grid (``z`` fastest)."""
    out = vecs[0]
    for v in vecs[1:]:
        out = (v[:, None] * out[None, :]).ravel()
    return out


class HelmholtzMatrix:
    """``A(m)`` at one frequency on ``grid`` (2-D or 3-D); :meth:`__call__` returns it as
    CSR.

    Attributes:
        indptr, indices: The fixed CSR pattern (symmetric).
        rows: ``(nnz,)``, the row of each stored entry.
        transpose: ``(nnz,)``, the values of ``A^T`` on the pattern are ``values[transpose]``.
        del_values, mass_values: ``DEL`` and ``B`` on the pattern.
        c: ``(Ne,)`` complex, the stretching diagonal ``C``.
        omega2: ``omega^2`` of the module docstring.
    """

    def __init__(self, grid: PMLGrid, stencil: Stencil, freq: float,
                 a0: float = PML_A0, f0: float = PML_F0,
                 shared: HelmholtzMatrix | None = None) -> None:
        if freq <= 0:
            raise ValueError(f"frequency must be positive; got {freq!r}")
        if stencil.ndim != grid.ndim:
            raise ValueError(f"a {stencil.ndim}-D stencil on a {grid.ndim}-D grid")
        self.grid, self.stencil, self.freq = grid, stencil, float(freq)
        self.omega2 = omega_squared(freq)
        d = grid.ndim
        beta = 2 * math.pi * a0 * f0 / freq
        gam = [stretching(ne, a, b, beta) for ne, (a, b) in zip(grid.ne, grid.layers)]
        second = [_second_difference(stretching(ne, a, b, beta, -0.5),
                                     stretching(ne, a, b, beta, 0.5), h)
                  for ne, (a, b), h in zip(grid.ne, grid.layers, grid.h)]
        n = grid.size_extended
        lap = sp.csr_matrix((n, n), dtype=complex)
        for a in range(d):
            for offset in itertools.product((-1, 0, 1), repeat=d - 1):
                k = sum(o != 0 for o in offset)
                w = stencil.lap[k] / (2 ** k * math.comb(d - 1, k))
                if w == 0:
                    continue
                factors = list(offset)
                factors.insert(a, None)
                lap = lap + w * _kron([second[b] if o is None else _target_diagonal(gam[b], o)
                                       for b, o in enumerate(factors)])
        self.c = _kron_vector(gam)
        self.shape = (n, n)
        if shared is not None:
            if shared.grid is not grid or shared.stencil != stencil:
                raise ValueError("shared= must be a matrix of the same grid and stencil")
            for name in ("indptr", "indices", "rows", "transpose", "mass_values"):
                setattr(self, name, getattr(shared, name))
            pattern = sp.csr_matrix((np.ones(self.indices.size), self.indices, self.indptr),
                                    shape=self.shape)
            self.del_values = _on_pattern(lap, pattern).astype(complex)
            return
        mass = sp.csr_matrix((n, n))
        for offset in itertools.product((-1, 0, 1), repeat=d):
            k = sum(o != 0 for o in offset)
            w = stencil.mass[k] / (2 ** k * math.comb(d, k))
            if w != 0:
                mass = mass + w * _kron([_shift(ne, o) for ne, o in zip(grid.ne, offset)])
        pattern = (abs(lap) + abs(mass)).tocsr()
        pattern.sort_indices()
        self.indptr, self.indices = pattern.indptr, pattern.indices
        self.rows = np.repeat(np.arange(n), np.diff(self.indptr))
        self.transpose = transpose_permutation(self.indptr, self.indices)
        self.del_values = _on_pattern(lap, pattern).astype(complex)
        self.mass_values = _on_pattern(mass, pattern).real.astype(float)

    @property
    def nnz(self) -> int:
        return self.indices.size

    def values(self, m: np.ndarray) -> np.ndarray:
        """``A(m)``'s values on the pattern for ``m`` ``(Ne,)`` (squared slowness)."""
        scale = self.omega2 * self.c * np.asarray(m, float)
        return self.del_values + scale[self.rows] * self.mass_values

    def __call__(self, m: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix((self.values(m), self.indices, self.indptr), shape=self.shape)

    def mass_times(self, u: np.ndarray) -> np.ndarray:
        """``B u`` for ``u`` ``(Ne,)`` or ``(Ne, k)``."""
        mass = sp.csr_matrix((self.mass_values, self.indices, self.indptr), shape=self.shape)
        return mass @ u

    def model_derivative(self, u: np.ndarray) -> np.ndarray:
        """``d(A(m) u) / dm`` as a diagonal: ``omega^2 c (B u)``, for ``u`` ``(Ne,)`` or
        ``(Ne, k)``."""
        cb = self.omega2 * self.c
        bu = self.mass_times(u)
        return (cb[:, None] if bu.ndim == 2 else cb) * bu


def _on_pattern(mat: sp.spmatrix, pattern: sp.csr_matrix) -> np.ndarray:
    """``mat``'s entries at ``pattern``'s positions (zero where ``mat`` has none; every
    entry of ``mat`` must lie on the pattern)."""
    n = pattern.shape[1]
    keys = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr)) * n + pattern.indices
    coo = sp.coo_matrix(mat)
    coo.sum_duplicates()
    where = np.searchsorted(keys, coo.row.astype(np.int64) * n + coo.col)
    if np.any(where >= keys.size) or np.any(keys[np.minimum(where, keys.size - 1)]
                                            != coo.row.astype(np.int64) * n + coo.col):
        raise RuntimeError("an entry lies off the pattern")
    out = np.zeros(keys.size, dtype=coo.data.dtype)
    out[where] = coo.data
    return out
