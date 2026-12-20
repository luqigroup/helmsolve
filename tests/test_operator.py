"""The scheme against the exact Green's function, and the adjoint and gradient against
linearization and finite differences."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse.linalg as spla
import scipy.special as ss
import torch

from helmsolve import Helmholtz2D, PMLGrid, optimal_stencil, points_per_wavelength
from helmsolve.acquisition import transmission_geometry
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.models import gaussian_lens, slowness


@pytest.mark.parametrize("n,h,f", [(201, 10.0, 4.0), (101, 20.0, 4.0)])
def test_green_function(n, h, f):
    """A unit source at a node of a 2 km/s medium against ``(i/4) h^2 H0^(2)(k r)`` (time
    dependence exp(+i omega t)), away from the source and the absorbing layers."""
    grid = PMLGrid((n, n), (h, h), pml=20)
    H = HelmholtzMatrix(grid, optimal_stencil(*points_per_wavelength(2, 2, h, f, f)), f)
    c = n // 2
    b = np.zeros(grid.size_extended, complex)
    b[grid.cut_index[c * n + c]] = 1.0
    u = grid.unflat(grid.cut(spla.spsolve(H(np.full(grid.size_extended, 0.25)).tocsc(), b)))
    z, x = grid.axes()
    r = np.hypot(z[:, None] - z[c], x[None, :] - x[c]) / 1000.0
    inner = (r > 0.2) & (np.abs(z[:, None] - z[c]) < 0.8 * z[c]) & (np.abs(x - x[c]) < 0.8 * x[c])
    exact = 0.25j * h ** 2 * ss.hankel2(0, 2 * np.pi * f / 2.0 * r[inner])
    assert np.abs(u[inner] - exact).max() <= 0.02 * np.abs(exact).max()


@pytest.fixture(scope="module")
def small_op():
    grid = PMLGrid((40, 48), (25.0, 25.0), pml=8)
    v = gaussian_lens((40, 48), 25.0, width_x=0.125, width_z=0.25)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 25.0, 3.0, 5.0))
    op = Helmholtz2D(grid, [3.0, 5.0], *transmission_geometry(grid, n_sources=7), st, workers=2)
    return op, grid.pad(grid.flat(slowness(v)))


def test_adjoint_identity(small_op):
    op, m = small_op
    rng = np.random.default_rng(0)
    dm = rng.standard_normal(m.size)
    V = rng.standard_normal((1,) + op.data_shape) + 1j * rng.standard_normal((1,) + op.data_shape)
    lhs = np.real(np.sum(np.conj(V) * op.jvp(m, dm)))
    rhs = op.vjp(m, V)[0] @ dm
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs)


def test_misfit_gradient(small_op):
    op, m = small_op
    rng = np.random.default_rng(1)
    obs = op.data(m)[0]
    m1 = m * (1 + 0.02 * rng.standard_normal(m.size))
    _, g, _ = op.misfit(m1, obs, 0.3)
    dm = 1e-3 * rng.standard_normal(m.size)
    vp = op.misfit(m1 + 1e-3 * dm, obs, 0.3, grad=False)[0][0]
    vm = op.misfit(m1 - 1e-3 * dm, obs, 0.3, grad=False)[0][0]
    assert abs((vp - vm) / 2e-3 - g[0] @ dm) <= 1e-6 * abs(g[0] @ dm)


def test_torch_layer(small_op):
    op, m = small_op
    rng = np.random.default_rng(2)
    mt = torch.tensor(np.stack([m, m * 1.01]), requires_grad=True)
    w = torch.tensor(rng.standard_normal((2,) + op.data_shape + (2,)))
    (op(mt) * w).sum().backward()
    V = w.numpy()[..., 0] + 1j * w.numpy()[..., 1]
    assert np.allclose(mt.grad.numpy(), op.vjp(mt.detach().numpy(), V), rtol=1e-10, atol=0)
