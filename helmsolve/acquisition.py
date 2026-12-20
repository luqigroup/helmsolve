"""Sources and receivers: placement on the grid, the source's spectrum, and the geometries
of the examples.

A point at a fractional grid position is spread over the nearest ``2 r`` nodes of each axis
by a windowed sinc (Hicks, 2002, Geophysics 67(1), 156-166): weight ``sinc(i -
x) I0(beta sqrt(1 - ((i - x) / r)^2)) / I0(beta)``, normalized to sum to one, with ``r = 4``
and ``beta = 6.31``; a point on a node takes that node alone. Injection (``S``, ``Ne x
n_src``) and sampling (``R``, ``n_rec x Ne``) use the same weights, so ``R`` is the
transpose of the injection of the receivers. Positions are in metres from the first
physical grid point, ``(z, x)``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from helmsolve.grid import PMLGrid

HICKS_RADIUS, HICKS_BETA = 4, 6.31


def _weights(pos: float, n: int, radius: int, beta: float):
    """Indices and weights of a fractional position ``pos`` on an axis of ``n`` nodes."""
    nearest = round(pos)
    if abs(pos - nearest) <= 1e-12:
        return np.array([min(max(nearest, 0), n - 1)]), np.ones(1)
    idx = np.arange(math.floor(pos) - radius + 1, math.floor(pos) + radius + 1)
    idx = idx[(idx >= 0) & (idx < n)]
    x = idx - pos
    w = np.sinc(x) * np.i0(beta * np.sqrt(np.clip(1 - (x / radius) ** 2, 0, None))) / np.i0(beta)
    w[np.abs(x) >= radius] = 0.0
    keep = w != 0
    if not keep.any() or w.sum() == 0:
        raise ValueError(f"position {pos!r} has no support on an axis of {n} nodes")
    return idx[keep], w[keep] / w[keep].sum()


def placement(grid: PMLGrid, z: np.ndarray, x: np.ndarray, radius: int = HICKS_RADIUS,
              beta: float = HICKS_BETA) -> sp.csc_matrix:
    """``Ne x k`` matrix spreading the points ``(z[j], x[j])`` (metres) onto the extended
    grid."""
    z, x = np.atleast_1d(np.asarray(z, float)), np.atleast_1d(np.asarray(x, float))
    if z.shape != x.shape or z.ndim != 1:
        raise ValueError(f"z and x must be 1-D of one length; got {z.shape}, {x.shape}")
    nz, nx = grid.n
    zg, xg = z / grid.h[0], x / grid.h[1]
    if zg.min() < 0 or zg.max() > nz - 1 or xg.min() < 0 or xg.max() > nx - 1:
        raise ValueError("every point must lie inside the physical grid")
    rows, cols, vals = [], [], []
    for j, (pz, px) in enumerate(zip(zg + grid.top, xg + grid.left)):
        iz, wz = _weights(pz, grid.ne[0], radius, beta)
        ix, wx = _weights(px, grid.ne[1], radius, beta)
        rows.append((ix[:, None] * grid.ne[0] + iz[None, :]).ravel())
        vals.append((wx[:, None] * wz[None, :]).ravel())
        cols.append(np.full(rows[-1].size, j))
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(grid.size_extended, z.size))


def ricker_spectrum(freq: float, f_peak: float) -> float:
    """The source's weight at ``freq``, ``f^2 exp(-(f / f_peak)^2)`` (a Ricker wavelet's
    amplitude spectrum up to a constant, as in the reference implementation)."""
    if f_peak <= 0:
        raise ValueError(f"f_peak must be positive; got {f_peak!r}")
    return freq ** 2 * math.exp(-(freq / f_peak) ** 2)


def transmission_geometry(grid: PMLGrid, n_sources: int = 50, receiver_stride: int = 1):
    """The lens example's survey: ``n_sources`` sources on the top row, evenly from the
    second to the third-to-last column, and a receiver at every
    ``receiver_stride``-th node of the second row from the bottom. Returns ``((z_src,
    x_src), (z_rec, x_rec))`` in metres."""
    nz, nx = grid.n
    hz, hx = grid.h
    xs = np.linspace(1.0, nx - 3.0, n_sources) * hx
    xr = np.arange(0, nx, receiver_stride) * hx
    return (np.zeros(n_sources), xs), (np.full(xr.size, (nz - 2) * hz), xr)
