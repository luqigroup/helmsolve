"""Sources and receivers: placement on the grid, the source's spectrum, and the geometries
of the examples.

A point at a fractional grid position is spread over the nearest ``2 r`` nodes of each axis
by a windowed sinc (Hicks, 2002, Geophysics 67(1), 156-166): weight ``sinc(i -
x) I0(beta sqrt(1 - ((i - x) / r)^2)) / I0(beta)``, normalized to sum to one, with ``r = 4``
and ``beta = 6.31``; a point on a node takes that node alone. Injection (``S``, ``Ne x
n_src``) and sampling (``R``, ``n_rec x Ne``) use the same weights, so ``R`` is the
transpose of the injection of the receivers. Positions are in metres from the first
physical grid point, ``(z, x)`` in 2-D and ``(z, x, y)`` in 3-D; in 3-D the weights are the
product of the three axes'.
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


def placement(grid: PMLGrid, z: np.ndarray, x: np.ndarray, y: np.ndarray | None = None,
              radius: int = HICKS_RADIUS, beta: float = HICKS_BETA) -> sp.csc_matrix:
    """``Ne x k`` matrix spreading the points ``(z[j], x[j])`` (or ``(z[j], x[j],
    y[j])``), in metres, onto the extended grid."""
    coords = [np.atleast_1d(np.asarray(c, float)) for c in (z, x, y) if c is not None]
    if len(coords) != grid.ndim or any(c.shape != coords[0].shape or c.ndim != 1
                                       for c in coords):
        raise ValueError(f"need {grid.ndim} 1-D coordinate arrays of one length; got "
                         f"{[c.shape for c in coords]}")
    scaled = [c / h for c, h in zip(coords, grid.h)]
    if any(s.min() < 0 or s.max() > k - 1 for s, k in zip(scaled, grid.n)):
        raise ValueError("every point must lie inside the physical grid")
    rows, cols, vals = [], [], []
    for j in range(coords[0].size):
        idx, w = np.zeros(1, np.int64), np.ones(1)
        stride = 1
        for s, ne, (near, _) in zip(scaled, grid.ne, grid.layers):
            ia, wa = _weights(s[j] + near, ne, radius, beta)
            idx = (ia[:, None] * stride + idx[None, :]).ravel()
            w = (wa[:, None] * w[None, :]).ravel()
            stride *= ne
        rows.append(idx)
        vals.append(w)
        cols.append(np.full(idx.size, j))
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(grid.size_extended, coords[0].size))


def ricker_spectrum(freq: float, f_peak: float) -> float:
    """The source's weight at ``freq``, ``f^2 exp(-(f / f_peak)^2)`` (a Ricker wavelet's
    amplitude spectrum up to a constant, as in the reference implementation)."""
    if f_peak <= 0:
        raise ValueError(f"f_peak must be positive; got {f_peak!r}")
    return freq ** 2 * math.exp(-(freq / f_peak) ** 2)


def transmission_geometry(grid: PMLGrid, n_sources: int = 50, receiver_stride: int = 1):
    """The lens example's survey: sources on the top plane, evenly from the second to the
    third-to-last node of each horizontal axis (``n_sources`` of them in 2-D, ``n_sources``
    per axis in 3-D), and a receiver at every ``receiver_stride``-th node of each horizontal
    axis on the second plane from the bottom. Returns ``((z_src, x_src[, y_src]), (z_rec,
    x_rec[, y_rec]))`` in metres."""
    nz, hz = grid.n[0], grid.h[0]
    src = [np.linspace(1.0, k - 3.0, n_sources) * h for k, h in zip(grid.n[1:], grid.h[1:])]
    rec = [np.arange(0, k, receiver_stride) * h for k, h in zip(grid.n[1:], grid.h[1:])]
    src = [c.ravel(order="F") for c in np.meshgrid(*src, indexing="ij")]
    rec = [c.ravel(order="F") for c in np.meshgrid(*rec, indexing="ij")]
    return ((np.zeros(src[0].size), *src), (np.full(rec[0].size, (nz - 2) * hz), *rec))
