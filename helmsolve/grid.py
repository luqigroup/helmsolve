"""The grid with its perfectly matched layer, in 2-D or 3-D, and the maps between the
physical model and the extended one the Helmholtz operator lives on.

The axes are ``(z, x)`` in 2-D and ``(z, x, y)`` in 3-D. A field on the grid is an array of
that shape; flattened, ``z`` varies fastest, then ``x``, then ``y`` (Fortran order), the
layout of the Kronecker products in :mod:`helmsolve.assembly`. :meth:`PMLGrid.pad` extends a
physical field into the layers by replicating its boundary values, so the medium stays
constant through them; :meth:`cut` takes the interior back. ``cut(pad(m)) == m``, but the
two are not adjoints: the adjoint of ``pad`` is :meth:`pad_adjoint`, which sums each
extended value onto the physical point it was copied from.
"""

from __future__ import annotations

import numpy as np

AXES = ("z", "x", "y")


class PMLGrid:
    """A grid ``n`` (``(nz, nx)`` or ``(nz, nx, ny)``) of spacing ``h`` metres (one per
    axis) with absorbing layers of ``pml`` points on every side, or of the given widths:
    ``top``/``bottom`` on ``z``, ``left``/``right`` on ``x`` and ``front``/``back`` on
    ``y``.

    Attributes:
        ndim: 2 or 3.
        n, ne: Physical and extended sizes.
        h: Spacing per axis, in metres.
        layers: ``((near, far), ...)``, the layer widths per axis.
        pad_index: ``(Ne,)``, the physical index that feeds each extended point.
        cut_index: ``(N,)``, the extended index of each physical point.
    """

    def __init__(self, n: tuple[int, ...], h: tuple[float, ...], pml: int = 20,
                 top: int | None = None, bottom: int | None = None,
                 left: int | None = None, right: int | None = None,
                 front: int | None = None, back: int | None = None) -> None:
        n = tuple(int(v) for v in n)
        if len(n) not in (2, 3) or len(h) != len(n):
            raise ValueError(f"n and h must both have 2 or 3 entries; got n={n!r}, h={h!r}")
        sides = [pml if s is None else int(s) for s in (top, bottom, left, right, front, back)]
        self.ndim = len(n)
        self.layers = tuple((sides[2 * a], sides[2 * a + 1]) for a in range(self.ndim))
        if min(n) < 1 or min(sides[:2 * self.ndim]) < 0 or min(h) <= 0:
            raise ValueError(f"need positive sizes and spacings and layers >= 0; got n={n!r}, "
                             f"h={h!r}, layers={self.layers!r}")
        self.n = n
        self.ne = tuple(k + a + b for k, (a, b) in zip(n, self.layers))
        self.h = tuple(float(v) for v in h)
        feed = [np.clip(np.arange(ke) - a, 0, k - 1)
                for ke, k, (a, _) in zip(self.ne, n, self.layers)]
        self.pad_index = np.ravel_multi_index(np.meshgrid(*feed, indexing="ij"), n,
                                              order="F").ravel(order="F")
        inner = [np.arange(k) + a for k, (a, _) in zip(n, self.layers)]
        self.cut_index = np.ravel_multi_index(np.meshgrid(*inner, indexing="ij"), self.ne,
                                              order="F").ravel(order="F")

    def _side(self, axis: int, far: int) -> int:
        if axis >= self.ndim:
            raise AttributeError(f"a {self.ndim}-D grid has no {AXES[axis]} axis")
        return self.layers[axis][far]

    top = property(lambda self: self._side(0, 0))
    bottom = property(lambda self: self._side(0, 1))
    left = property(lambda self: self._side(1, 0))
    right = property(lambda self: self._side(1, 1))
    front = property(lambda self: self._side(2, 0))
    back = property(lambda self: self._side(2, 1))

    @property
    def size(self) -> int:
        """Physical points, ``N``."""
        return int(np.prod(self.n))

    @property
    def size_extended(self) -> int:
        """Extended points, ``Ne``."""
        return int(np.prod(self.ne))

    def __repr__(self) -> str:
        shape = lambda s: "x".join(str(v) for v in s)
        return (f"PMLGrid({shape(self.n)} -> {shape(self.ne)}, h={self.h}, "
                f"layers={self.layers})")

    def flat(self, field: np.ndarray) -> np.ndarray:
        """``(..., *n)`` to ``(..., N)``, ``z`` fastest."""
        field = np.asarray(field)
        d = self.ndim
        moved = np.moveaxis(field, range(-d, 0), range(-1, -d - 1, -1))
        return moved.reshape(field.shape[:-d] + (-1,))

    def unflat(self, v: np.ndarray, extended: bool = False) -> np.ndarray:
        """``(..., N)`` or ``(..., Ne)`` to ``(..., *n)`` (or ``(..., *ne)``)."""
        shape = self.ne if extended else self.n
        v = np.asarray(v)
        d = self.ndim
        out = v.reshape(v.shape[:-1] + tuple(reversed(shape)))
        return np.moveaxis(out, range(-d, 0), range(-1, -d - 1, -1))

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

    def axes(self) -> tuple[np.ndarray, ...]:
        """Physical coordinates per axis, in metres from the first grid point."""
        return tuple(np.arange(k) * s for k, s in zip(self.n, self.h))
