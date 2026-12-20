"""The Helmholtz matrix at one frequency (Chen, Cheng, Feng and Wu, 2013):

    A(m) = DEL + omega^2 C diag(m) B,     omega^2 = 1e-6 (2 pi f)^2,

with ``m`` the squared slowness (s^2/km^2) on the extended grid, ``DEL`` the stretched,
angle-blended Laplacian, ``C`` the diagonal of the stretching factors ``gamma_z gamma_x``
and ``B`` the anti-lumped mass. The ``1e-6`` turns km^-2 into m^-2, as the spacing is in
metres. Along an axis the stretched second difference of row ``i`` is ``(g_{i-1/2} u_{i-1} -
(g_{i-1/2} + g_{i+1/2}) u_i + g_{i+1/2} u_{i+1}) / h^2`` with ``g = 1 / gamma`` at the faces;
the axis-aligned part of ``DEL`` carries the other axis' ``gamma`` at the node, the rotated
part that ``gamma`` one node over (at the node the diagonal arm reaches). This follows the
Julia reference implementation (``SVGDADMMSampler.jl``,
``src/fwi/helmholtz.jl``), which the tests match.

Only ``diag(m)`` depends on the model, so :class:`HelmholtzMatrix` stores ``DEL`` and ``B``
on one sparsity pattern (CSR, their union) and forms ``A(m)``'s values as ``DEL + (omega^2 c
m)[row] B``, ``O(nnz)`` with no new pattern; ``A`` is not symmetric inside the layers, but
its pattern is, so ``A^T`` and ``A^H`` live on the same pattern with the values permuted by
:attr:`HelmholtzMatrix.transpose` (and conjugated).
"""

from __future__ import annotations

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


class HelmholtzMatrix:
    """``A(m)`` at one frequency on ``grid``; :meth:`__call__` returns it as CSR.

    Attributes:
        indptr, indices: The fixed CSR pattern (symmetric).
        rows: ``(nnz,)``, the row of each stored entry.
        transpose: ``(nnz,)``, the values of ``A^T`` on the pattern are ``values[transpose]``.
        del_values, mass_values: ``DEL`` and ``B`` on the pattern.
        c: ``(Ne,)`` complex, the stretching diagonal ``C``.
        omega2: ``omega^2`` of the module docstring.
    """

    def __init__(self, grid: PMLGrid, stencil: Stencil, freq: float,
                 a0: float = PML_A0, f0: float = PML_F0) -> None:
        if freq <= 0:
            raise ValueError(f"frequency must be positive; got {freq!r}")
        self.grid, self.stencil, self.freq = grid, stencil, float(freq)
        self.omega2 = omega_squared(freq)
        nze, nxe = grid.ne
        beta = 2 * math.pi * a0 * f0 / freq
        gz, gx = (stretching(n, a, b, beta) for n, a, b in
                  ((nze, grid.top, grid.bottom), (nxe, grid.left, grid.right)))
        dzz = _second_difference(stretching(nze, grid.top, grid.bottom, beta, -0.5),
                                 stretching(nze, grid.top, grid.bottom, beta, 0.5), grid.h[0])
        dxx = _second_difference(stretching(nxe, grid.left, grid.right, beta, -0.5),
                                 stretching(nxe, grid.left, grid.right, beta, 0.5), grid.h[1])
        b, w = stencil.b, (1 - stencil.b) / 2
        kron = lambda x, z: sp.kron(x, z, format="csr")
        lap = (b * (kron(dxx, sp.diags(gz)) + kron(sp.diags(gx), dzz))
               + w * (kron(dxx, _target_diagonal(gz, 1)) + kron(_target_diagonal(gx, 1), dzz))
               + w * (kron(dxx, _target_diagonal(gz, -1)) + kron(_target_diagonal(gx, -1), dzz)))
        shift = lambda kx, kz: kron(_shift(nxe, kx), _shift(nze, kz))
        n = nze * nxe
        mass = stencil.c * sp.identity(n, format="csr")
        mass = mass + stencil.d * 0.25 * (shift(-1, 0) + shift(1, 0) + shift(0, -1) + shift(0, 1))
        mass = mass + stencil.e * 0.25 * (shift(-1, 1) + shift(1, -1) + shift(-1, -1) + shift(1, 1))
        self.c = (gz[None, :] * gx[:, None]).ravel()           # z fastest
        pattern = (abs(lap) + abs(mass)).tocsr()
        pattern.sort_indices()
        self.indptr, self.indices = pattern.indptr, pattern.indices
        self.rows = np.repeat(np.arange(n), np.diff(self.indptr))
        self.transpose = transpose_permutation(self.indptr, self.indices)
        self.del_values = _on_pattern(lap, pattern).astype(complex)
        self.mass_values = _on_pattern(mass, pattern).real.astype(float)
        self.shape = (n, n)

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
