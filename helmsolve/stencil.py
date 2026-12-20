"""The optimal compact stencils (9 points in 2-D, 27 in 3-D) and the absorbing layer's
coordinate stretching.

**Stencil.** Each second derivative along an axis is the average of the 3-point second
differences along that axis taken on the neighbouring lines (the lines through the node and
through its neighbours on the other axes), and the mass is spread over the node and its
neighbours. Both are grouped by how many coordinates of the offset are nonzero: ``lap[k]`` is
the total weight of the lines offset along ``k`` of the other axes, ``mass[k]`` that of the
neighbours offset along ``k`` axes, each shared evenly within its group, and each list sums
to one. In 2-D, ``lap = (b, 1 - b)`` and ``mass = (c, d, e)``, the 9-point scheme of Chen,
Cheng, Feng and Wu (2013, Int. J. Numer. Anal. Model. 10(2), 389-410) as the Julia
reference implements it; in 3-D the same construction gives 27 points with ``lap = (a0, a1,
a2)`` and ``mass = (c0, c1, c2, c3)``.

The free weights minimize the error of the discrete dispersion relation over propagation
directions and the grid's points per wavelength ``G`` in ``[G_min, G_max]``, subject to each
lying in ``[-1, 1]``: a convex quadratic program, solved exactly by trying every face of the
box (``3^k`` of them for ``k`` free weights) and keeping the feasible one with the smallest
residual. With ``P_a = cos(xi_a)`` and ``e_k`` the elementary symmetric polynomials, the
symbols are

    L(xi) = sum_a (2 P_a - 2) sum_k lap[k] e_k(P without a) / C(d - 1, k),
    M(xi) = sum_k mass[k] e_k(P) / C(d, k),

and the dispersion relation on a grid of ``G`` points per wavelength is ``L(xi) + (2 pi /
G)^2 M(xi) = 0`` at ``xi = (2 pi / G) direction``.

**Absorbing layer.** Along each axis the coordinate is stretched by

    gamma(x) = 1 - i beta (d_near / L)^2 - i beta (d_far / L)^2,   beta = 2 pi a0 f0 / f,

with ``d_near``, ``d_far`` the depths into the two layers (zero outside) and ``L`` the
thicker layer's width; quadratic in depth, so the damping and its derivative vanish at the
interface. Defaults ``a0 = 1.79``, ``f0 = 1`` Hz.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stencil:
    """Weights of the Laplacian's lines ``lap`` (``d`` entries) and of the mass ``mass``
    (``d + 1`` entries), grouped by the number of nonzero offsets (module docstring)."""

    lap: tuple[float, ...]
    mass: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "lap", tuple(float(v) for v in self.lap))
        object.__setattr__(self, "mass", tuple(float(v) for v in self.mass))
        if len(self.lap) not in (2, 3) or len(self.mass) != len(self.lap) + 1:
            raise ValueError(f"need 2 or 3 Laplacian weights and one more mass weight; got "
                             f"{self.lap!r}, {self.mass!r}")
        for name, w in (("lap", self.lap), ("mass", self.mass)):
            if abs(sum(w) - 1.0) > 1e-8:
                raise ValueError(f"the {name} weights must sum to 1; got {sum(w)!r}")

    @classmethod
    def from_2d(cls, b: float, c: float, d: float, e: float) -> Stencil:
        """The 2-D stencil from the weights ``(b, c, d, e)`` of Chen et al. (2013)."""
        return cls((b, 1.0 - b), (c, d, e))

    @property
    def ndim(self) -> int:
        return len(self.lap)

    def _two_d(self, value):
        if self.ndim != 2:
            raise AttributeError("b, c, d and e name the weights of the 2-D stencil")
        return value

    @property
    def b(self) -> float:
        return self._two_d(self.lap[0])

    @property
    def c(self) -> float:
        return self._two_d(self.mass[0])

    @property
    def d(self) -> float:
        return self._two_d(self.mass[1])

    @property
    def e(self) -> float:
        return self._two_d(self.mass[2])

    def symbols(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(L, M)`` at the scaled wavenumbers ``xi`` ``(..., d)`` (module docstring)."""
        return _symbols(self.lap, self.mass, xi)

    def phase_error(self, g: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """Relative error of the numerical phase velocity, ``k / k_h - 1``, at ``G`` points
        per wavelength ``g`` ``(m,)`` and unit ``directions`` ``(p, d)``: ``(m, p)``. The
        numerical wavenumber is sought in ``[k / 2, 3 k / 2]``; where it lies outside (only
        at about three points per wavelength or fewer) the error is ``nan``."""
        k = (2 * math.pi / np.atleast_1d(np.asarray(g, float)))[:, None]
        dirs = np.asarray(directions, float)[None, :, :]
        lo = np.broadcast_to(0.5 * k, (k.shape[0], dirs.shape[1])).copy()
        hi = 3.0 * lo
        for _ in range(60):          # bisection: L + k^2 M is k^2 > 0 at 0, falls through 0
            mid = 0.5 * (lo + hi)
            lsym, msym = self.symbols(mid[..., None] * dirs)
            short = lsym + k ** 2 * msym > 0
            lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
        kh = 0.5 * (lo + hi)
        bracketed = (kh > 0.5 * k * (1 + 1e-9)) & (kh < 1.5 * k * (1 - 1e-9))
        return np.where(bracketed, k / kh - 1.0, np.nan)


def _elementary(p: np.ndarray, k: int) -> np.ndarray:
    """``e_k`` of the last axis of ``p``."""
    d = p.shape[-1]
    if k == 0:
        return np.ones(p.shape[:-1])
    return sum(np.prod(p[..., list(c)], -1) for c in itertools.combinations(range(d), k))


def _symbols(lap, mass, xi):
    xi = np.asarray(xi, float)
    d = xi.shape[-1]
    p = np.cos(xi)
    lsym = np.zeros(xi.shape[:-1])
    for a in range(d):
        others = np.delete(p, a, axis=-1)
        avg = sum(w * _elementary(others, k) / math.comb(d - 1, k) for k, w in enumerate(lap))
        lsym = lsym + (2 * p[..., a] - 2) * avg
    msym = sum(w * _elementary(p, k) / math.comb(d, k) for k, w in enumerate(mass))
    return lsym, msym


def standard_stencil(ndim: int = 2) -> Stencil:
    """The ``2 d + 1``-point Laplacian with a lumped mass."""
    return Stencil((1.0,) + (0.0,) * (ndim - 1), (1.0,) + (0.0,) * ndim)


def points_per_wavelength(v_min: float, v_max: float, h: float, f_min: float,
                          f_max: float) -> tuple[float, float]:
    """``(G_min, G_max)`` with ``G = v / (h f)``, ``v`` in km/s and ``h`` in metres."""
    if min(v_min, v_max, h, f_min, f_max) <= 0:
        raise ValueError("velocities, spacing and frequencies must be positive")
    return 1000.0 * v_min / (h * f_max), 1000.0 * v_max / (h * f_min)


def directions(ndim: int, n_theta: int, n_phi: int | None = None) -> np.ndarray:
    """Unit directions ``(p, d)`` covering the stencil's symmetry: ``(cos t, sin t)`` for
    ``t`` in ``[0, pi/4]`` in 2-D; ``(cos f, sin f cos t, sin f sin t)`` for ``t`` in ``[0,
    pi/4]`` and ``f`` in ``[0, pi/2]`` in 3-D."""
    theta = np.linspace(0.0, math.pi / 4, n_theta)
    if ndim == 2:
        return np.stack([np.cos(theta), np.sin(theta)], -1)
    phi = np.linspace(0.0, math.pi / 2, n_phi or n_theta)
    t, f = np.meshgrid(theta, phi, indexing="ij")
    return np.stack([np.cos(f), np.sin(f) * np.cos(t), np.sin(f) * np.sin(t)], -1).reshape(-1, 3)


def optimal_stencil(g_min: float, g_max: float, n_theta: int | None = None,
                    n_density: int | None = None, *, ndim: int = 2) -> Stencil:
    """The stencil fitted over ``G`` in ``[g_min, g_max]`` (module docstring). In 2-D a
    single ``G`` samples 500 angles, a range 10 angles by 100 values of ``1 / G`` (the Julia
    reference's choices); in 3-D a single ``G`` samples 40 by 40 directions, a range 10 by
    10 directions by 40 values of ``1 / G``."""
    if not 0 < g_min <= g_max:
        raise ValueError(f"need 0 < g_min <= g_max; got {g_min!r}, {g_max!r}")
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3; got {ndim!r}")
    single = math.isclose(g_min, g_max, rel_tol=1e-8)
    if ndim == 2:
        return _optimal_2d(g_min, g_max, single, n_theta, n_density)
    n_theta = n_theta or (40 if single else 10)
    n_density = n_density or (1 if single else 40)
    inv_g = (np.array([1.0 / g_max]) if n_density == 1
             else np.linspace(1.0 / g_max, 1.0 / g_min, n_density))
    g = 1.0 / inv_g
    xi = (2 * math.pi / g)[:, None, None] * directions(3, n_theta)[None]
    # Free weights: lap[0], lap[1] (lap[2] = 1 - lap[0] - lap[1]) and mass[1:]
    # (mass[0] = 1 - sum); the relation times G^2 / 2 is affine in them.
    def residual(lap, mass):
        lsym, msym = _symbols(lap, mass, xi)
        return ((g[:, None] ** 2 / 2) * lsym + 2 * math.pi ** 2 * msym).ravel()
    base = residual((0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))
    cols = [residual((1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) - base,
            residual((0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 0.0)) - base]
    cols += [residual((0.0, 0.0, 1.0), tuple(float(i == j) for i in range(4))) - base
             for j in (1, 2, 3)]
    x = _box_least_squares(np.stack(cols, -1), -base, -1.0, 1.0)
    return Stencil((x[0], x[1], 1.0 - x[0] - x[1]), (1.0 - x[2] - x[3] - x[4], x[2], x[3], x[4]))


def _optimal_2d(g_min, g_max, single, n_theta, n_density) -> Stencil:
    """The 2-D fit in the closed form of the Julia reference (same columns, same order of
    the faces, so the same minimizer where it is not unique)."""
    n_theta = n_theta or (500 if single else 10)
    n_density = n_density or (1 if single else 100)
    theta = np.linspace(0.0, math.pi / 4, n_theta)
    inv_g = (np.array([1.0 / g_max]) if n_density == 1
             else np.linspace(1.0 / g_max, 1.0 / g_min, n_density))
    g = (1.0 / inv_g)[:, None]
    w = 2 * math.pi / g
    p, q = np.cos(w * np.cos(theta)), np.cos(w * np.sin(theta))
    a = np.stack([2 * g ** 2 * (1 - p - q + p * q), math.pi ** 2 * (2 - p - q),
                  2 * math.pi ** 2 * (1 - p * q)], -1).reshape(-1, 3)
    y = (2 * math.pi ** 2 + g ** 2 * (2 * p * q - p - q)).ravel()
    b, d, e = _box_least_squares(a, y, -1.0, 1.0)
    return Stencil((b, 1.0 - b), (1.0 - d - e, d, e))


def _box_least_squares(a: np.ndarray, y: np.ndarray, lo: float, hi: float) -> list[float]:
    """``argmin |a x - y|`` over ``lo <= x_i <= hi``, exactly, by the faces of the box."""
    k = a.shape[1]
    gram, rhs = a.T @ a, a.T @ y
    best, best_obj = None, math.inf
    for state in itertools.product((None, lo, hi), repeat=k):
        x = np.array([0.0 if s is None else s for s in state])
        free = [i for i, s in enumerate(state) if s is None]
        if free:
            fixed = [i for i in range(k) if i not in free]
            r = rhs[free] - gram[np.ix_(free, fixed)] @ x[fixed]
            try:
                xf = np.linalg.solve(gram[np.ix_(free, free)], r)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(xf)) or np.any(xf < lo - 1e-12) or np.any(xf > hi + 1e-12):
                continue
            x[free] = np.clip(xf, lo, hi)
        obj = float(np.sum((a @ x - y) ** 2))
        if obj < best_obj:
            best, best_obj = x, obj
    if best is None:
        raise RuntimeError("no feasible point found")
    return [float(v) for v in best]


def stretching(n_ext: int, near: int, far: int, beta: float,
               offset: float = 0.0) -> np.ndarray:
    """``gamma`` at the points ``0 .. n_ext - 1`` (plus ``offset``, half a cell for the
    faces) of an axis whose layers are ``near`` and ``far`` points wide."""
    width = max(near, far)
    coord = np.arange(n_ext) + offset
    if width == 0:
        return np.ones(n_ext, complex)
    d_near = np.maximum(near - coord - 0.5, 0.0)
    d_far = np.maximum(coord + 0.5 - (n_ext - far), 0.0)
    return 1.0 - 1j * beta * ((d_near / width) ** 2 + (d_far / width) ** 2)
