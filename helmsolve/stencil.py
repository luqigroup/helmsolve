"""The optimal rotated 9-point stencil and the absorbing layer's coordinate stretching.

**Stencil** (Chen, Cheng, Feng and Wu, 2013, Int. J. Numer. Anal. Model. 10(2), 389-410).
The Laplacian is the blend ``b`` (axis-aligned) and ``1 - b`` (rotated by 45 degrees) of
two 5-point Laplacians, and the mass is anti-lumped, ``c`` on the centre, ``d`` on the four
axial and ``e`` on the four diagonal neighbours, ``c + d + e = 1``. ``(b, d, e)`` minimize
the error of the discrete dispersion relation over propagation angles in ``[0, pi/4]`` and
the grid's points per wavelength ``G`` in ``[G_min, G_max]``, subject to ``-1 <= b, d, e <=
1``: a convex quadratic program in three unknowns, solved exactly by trying every face of
the box (27 of them) and keeping the feasible one with the smallest residual.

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
    """Weights ``b`` (axis-aligned Laplacian) and ``c, d, e`` (mass; they sum to one)."""

    b: float
    c: float
    d: float
    e: float

    def __post_init__(self):
        if abs(self.c + self.d + self.e - 1.0) > 1e-8:
            raise ValueError(f"c + d + e must be 1; got {self.c + self.d + self.e!r}")


def standard_stencil() -> Stencil:
    """The 5-point Laplacian with a lumped mass."""
    return Stencil(1.0, 1.0, 0.0, 0.0)


def points_per_wavelength(v_min: float, v_max: float, h: float, f_min: float,
                          f_max: float) -> tuple[float, float]:
    """``(G_min, G_max)`` with ``G = v / (h f)``, ``v`` in km/s and ``h`` in metres."""
    if min(v_min, v_max, h, f_min, f_max) <= 0:
        raise ValueError("velocities, spacing and frequencies must be positive")
    return 1000.0 * v_min / (h * f_max), 1000.0 * v_max / (h * f_min)


def optimal_stencil(g_min: float, g_max: float, n_theta: int | None = None,
                    n_density: int | None = None) -> Stencil:
    """The stencil fitted over ``G`` in ``[g_min, g_max]`` (module docstring); a single
    ``G`` samples 500 angles, a range 10 angles by 100 values of ``1 / G``."""
    if not 0 < g_min <= g_max:
        raise ValueError(f"need 0 < g_min <= g_max; got {g_min!r}, {g_max!r}")
    single = math.isclose(g_min, g_max, rel_tol=1e-8)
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
    return Stencil(b, 1.0 - d - e, d, e)


def _box_least_squares(a: np.ndarray, y: np.ndarray, lo: float, hi: float):
    """``argmin |a x - y|`` over ``lo <= x_i <= hi`` for three unknowns, exactly."""
    gram, rhs = a.T @ a, a.T @ y
    best, best_obj = None, math.inf
    for state in itertools.product((None, lo, hi), repeat=3):
        x = np.array([0.0 if s is None else s for s in state])
        free = [i for i, s in enumerate(state) if s is None]
        if free:
            fixed = [i for i in range(3) if i not in free]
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
    return float(best[0]), float(best[1]), float(best[2])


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
