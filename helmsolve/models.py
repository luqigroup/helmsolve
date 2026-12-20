"""Velocity models of the examples, and the change between velocity and squared slowness
(velocity in km/s, squared slowness ``m = 1 / v^2`` in s^2/km^2)."""

from __future__ import annotations

import numpy as np


def gaussian_lens(n: tuple[int, ...] = (200, 200), h: float = 10.0, background: float = 2.0,
                  contrast: float = 0.6, width_x: float = 0.25, width_z: float = 0.5,
                  width_y: float | None = None) -> np.ndarray:
    """A Gaussian low-velocity lens at the centre of a constant background, ``(nz, nx)`` or
    ``(nz, nx, ny)`` km/s: ``v = background - contrast exp(-sum_a ((x_a - c_a) /
    width_a)^2)`` with widths in km (``width_y`` defaults to ``width_x``) and node ``i`` at
    ``(i + 1) h``, centred at half the model's extent (in 2-D the lens of
    ``SVGDADMMSampler.jl``'s example: 2 km by 2 km on a 10 m grid)."""
    widths = (width_z, width_x, width_x if width_y is None else width_y)[:len(n)]
    if len(n) not in (2, 3):
        raise ValueError(f"n must have 2 or 3 entries; got {n!r}")
    if background <= contrast or min(*widths, h) <= 0:
        raise ValueError("need background > contrast and positive widths and spacing")
    arg = np.zeros(tuple(n))
    for a, (k, w) in enumerate(zip(n, widths)):
        c = (np.arange(k) + 1) * h / 1000.0 - k * h / 2000.0
        shape = [1] * len(n)
        shape[a] = k
        arg = arg + (c.reshape(shape) / w) ** 2
    return background - contrast * np.exp(-arg)


def slowness(v: np.ndarray) -> np.ndarray:
    """``1 / v^2``."""
    v = np.asarray(v, float)
    if np.any(v <= 0):
        raise ValueError("velocity must be positive")
    return 1.0 / v ** 2


def velocity(m: np.ndarray) -> np.ndarray:
    """``1 / sqrt(m)``."""
    m = np.asarray(m, float)
    if np.any(m <= 0):
        raise ValueError("squared slowness must be positive")
    return 1.0 / np.sqrt(m)
