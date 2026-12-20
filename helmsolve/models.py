"""Velocity models of the examples, and the change between velocity and squared slowness
(velocity in km/s, squared slowness ``m = 1 / v^2`` in s^2/km^2)."""

from __future__ import annotations

import numpy as np


def gaussian_lens(n: tuple[int, int] = (200, 200), h: float = 10.0, background: float = 2.0,
                  contrast: float = 0.6, width_x: float = 0.25,
                  width_z: float = 0.5) -> np.ndarray:
    """A Gaussian low-velocity lens at the centre of a constant background, ``(nz, nx)``
    km/s: ``v = background - contrast exp(-((x - xc) / width_x)^2 - ((z - zc) / width_z)^2)``
    with widths in km and node ``i`` at ``(i + 1) h``, centred at half the model's extent
    (the lens of ``SVGDADMMSampler.jl``'s example: 2 km by 2 km on a 10 m grid)."""
    nz, nx = n
    if background <= contrast or min(width_x, width_z, h) <= 0:
        raise ValueError("need background > contrast and positive widths and spacing")
    z = (np.arange(nz) + 1) * h / 1000.0
    x = (np.arange(nx) + 1) * h / 1000.0
    zc, xc = nz * h / 2000.0, nx * h / 2000.0
    return background - contrast * np.exp(-((x[None, :] - xc) / width_x) ** 2
                                          - ((z[:, None] - zc) / width_z) ** 2)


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
