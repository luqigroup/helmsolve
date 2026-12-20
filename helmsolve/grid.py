"""The grid with its perfectly matched layer, and the maps between the physical model and
the extended one the Helmholtz operator lives on.

A field on the grid is an array ``(nz, nx)``; flattened, ``z`` varies fastest
(``index = ix * nz + iz``, Fortran order), the layout of the Kronecker products in
:mod:`helmsolve.assembly`. :meth:`PMLGrid.pad` extends a physical field into the layers by
replicating its boundary values, so the medium stays constant through them; :meth:`cut`
takes the interior back. ``cut(pad(m)) == m``, but the two are not adjoints: the adjoint of
``pad`` is :meth:`pad_adjoint`, which sums each extended value onto the physical point it
was copied from.
"""

from __future__ import annotations

import numpy as np


class PMLGrid:
    """A 2-D grid ``(nz, nx)`` of spacing ``(hz, hx)`` metres with absorbing layers of
    ``top``, ``bottom``, ``left`` and ``right`` points (default ``pml`` on every side).

    Attributes:
        n, ne: Physical and extended sizes ``(nz, nx)``.
        h: Spacing ``(hz, hx)`` in metres.
        pad_index: ``(Ne,)``, the physical index that feeds each extended point.
        cut_index: ``(N,)``, the extended index of each physical point.
    """

    def __init__(self, n: tuple[int, int], h: tuple[float, float], pml: int = 20,
                 top: int | None = None, bottom: int | None = None,
                 left: int | None = None, right: int | None = None) -> None:
        nz, nx = (int(v) for v in n)
        sides = [pml if s is None else int(s) for s in (top, bottom, left, right)]
        if nz < 1 or nx < 1 or min(sides) < 0 or min(h) <= 0:
            raise ValueError(f"need positive sizes and spacings and layers >= 0; got n={n!r}, "
                             f"h={h!r}, layers={sides!r}")
        self.top, self.bottom, self.left, self.right = sides
        self.n = (nz, nx)
        self.ne = (nz + self.top + self.bottom, nx + self.left + self.right)
        self.h = (float(h[0]), float(h[1]))
        nze, nxe = self.ne
        iz = np.clip(np.arange(nze) - self.top, 0, nz - 1)
        ix = np.clip(np.arange(nxe) - self.left, 0, nx - 1)
        self.pad_index = (ix[:, None] * nz + iz[None, :]).ravel()
        jz = np.arange(nz) + self.top
        jx = np.arange(nx) + self.left
        self.cut_index = (jx[:, None] * nze + jz[None, :]).ravel()

    @property
    def size(self) -> int:
        """Physical points, ``nz * nx``."""
        return self.n[0] * self.n[1]

    @property
    def size_extended(self) -> int:
        """Extended points, ``Ne``."""
        return self.ne[0] * self.ne[1]

    def __repr__(self) -> str:
        return (f"PMLGrid({self.n[0]}x{self.n[1]} -> {self.ne[0]}x{self.ne[1]}, "
                f"h={self.h}, layers=(top {self.top}, bottom {self.bottom}, left "
                f"{self.left}, right {self.right}))")

    @staticmethod
    def flat(field: np.ndarray) -> np.ndarray:
        """``(..., nz, nx)`` to ``(..., nz * nx)``, ``z`` fastest."""
        field = np.asarray(field)
        return np.swapaxes(field, -1, -2).reshape(field.shape[:-2] + (-1,))

    def unflat(self, v: np.ndarray, extended: bool = False) -> np.ndarray:
        """``(..., N)`` or ``(..., Ne)`` to ``(..., nz, nx)``."""
        nz, nx = self.ne if extended else self.n
        v = np.asarray(v)
        return np.swapaxes(v.reshape(v.shape[:-1] + (nx, nz)), -1, -2)

    def pad(self, m: np.ndarray) -> np.ndarray:
        """Physical ``(..., N)`` to extended ``(..., Ne)`` by edge replication."""
        return np.asarray(m)[..., self.pad_index]

    def cut(self, me: np.ndarray) -> np.ndarray:
        """Extended ``(..., Ne)`` to physical ``(..., N)``, the interior block."""
        return np.asarray(me)[..., self.cut_index]

    def pad_adjoint(self, me: np.ndarray) -> np.ndarray:
        """The adjoint of :meth:`pad`: ``(..., Ne)`` summed onto ``(..., N)``."""
        me = np.asarray(me)
        out = np.zeros(me.shape[:-1] + (self.size,), dtype=me.dtype)
        np.add.at(out, (..., self.pad_index), me)
        return out

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical coordinates ``(z, x)`` in metres from the first grid point."""
        return (np.arange(self.n[0]) * self.h[0], np.arange(self.n[1]) * self.h[1])
