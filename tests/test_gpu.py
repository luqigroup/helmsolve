"""The GPU path (cuDSS) against the CPU path; skipped without a GPU or cuDSS."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from helmsolve import Helmholtz, PMLGrid, optimal_stencil, points_per_wavelength
from helmsolve.acquisition import transmission_geometry
from helmsolve.models import gaussian_lens, slowness


def _cudss_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from helmsolve.solvers.cudss import _nvmath
        _nvmath()
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _cudss_available(), reason="needs a GPU and cuDSS")
@pytest.mark.parametrize("n,h,n_sources", [((40, 48), 25.0, 7), ((12, 14, 13), 50.0, 3)],
                         ids=["2d", "3d"])
def test_gpu_matches_cpu(n, h, n_sources):
    grid = PMLGrid(n, (h,) * len(n), pml=6)
    v = gaussian_lens(n, h, width_x=0.125, width_z=0.25)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), h, 3.0, 5.0), ndim=len(n))
    geometry = transmission_geometry(grid, n_sources)
    cpu = Helmholtz(grid, [3.0, 5.0], *geometry, st)
    gpu = Helmholtz(grid, [3.0, 5.0], *geometry, st, solver="cudss")
    m = grid.pad(grid.flat(slowness(v)))
    obs = cpu.data(m)[0]
    rng = np.random.default_rng(0)
    m2 = np.stack([m * (1 + 0.02 * rng.standard_normal(m.size)), m])
    vc, gc, dc = cpu.misfit(m2, obs, 0.3)
    vg, gg, dg = gpu.misfit(m2, obs, 0.3)
    assert np.allclose(vg, vc, rtol=1e-9, atol=1e-12)
    assert np.abs(gg - gc).max() <= 1e-9 * np.abs(gc).max()
    assert np.abs(dg - dc).max() <= 1e-11 * np.abs(dc).max()
    assert np.abs(gpu.data(m2) - dc).max() <= 1e-11 * np.abs(dc).max()
    V = rng.standard_normal(dc.shape) + 1j * rng.standard_normal(dc.shape)
    jc = cpu.vjp(m2, V)
    assert np.abs(gpu.vjp(m2, V) - jc).max() <= 1e-9 * np.abs(jc).max()
