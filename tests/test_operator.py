"""The scheme against the exact Green's functions in 2-D and 3-D, the 3-D stencil's
dispersion, and the adjoint and gradient against linearization and finite differences in
both."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse.linalg as spla
import scipy.special as ss
import torch

from helmsolve import Helmholtz, PMLGrid, optimal_stencil, points_per_wavelength
from helmsolve.acquisition import transmission_geometry
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.models import gaussian_lens, slowness
from helmsolve.solvers import superlu
from helmsolve.stencil import directions, standard_stencil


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


def test_green_function_3d():
    """A unit source at a node of a 2 km/s medium against ``-h^3 exp(-i k r) / (4 pi r)``
    (``r`` in metres), 13 points per wavelength, away from the source and the layers."""
    n, h, f = 25, 25.0, 6.0
    grid = PMLGrid((n, n, n), (h, h, h), pml=6)
    H = HelmholtzMatrix(grid, optimal_stencil(*points_per_wavelength(2, 2, h, f, f), ndim=3), f)
    c = n // 2
    b = np.zeros(grid.size_extended, complex)
    b[grid.cut_index[c + n * c + n * n * c]] = 1.0
    lu = superlu.SuperLU(H)
    x = superlu.SuperLUFactor(lu.matrix(H.values(np.full(grid.size_extended, 0.25)),
                                        complex)).solve(b[lu.order])
    u = np.empty_like(x)
    u[lu.order] = x
    u = grid.unflat(grid.cut(u))
    z, x, y = grid.axes()
    r = np.sqrt((z[:, None, None] - z[c]) ** 2 + (x[None, :, None] - x[c]) ** 2
                + (y[None, None, :] - y[c]) ** 2)
    box = lambda q: np.abs(q - q[c]) < 0.8 * q[c]
    inner = (r > 2 * h) & box(z)[:, None, None] & box(x)[None, :, None] & box(y)[None, None, :]
    exact = -h ** 3 * np.exp(-2j * np.pi * f / 2000.0 * r[inner]) / (4 * np.pi * r[inner])
    assert np.abs(u[inner] - exact).max() <= 0.03 * np.abs(exact).max()


def test_stencil_3d():
    """The fitted 27-point weights keep the phase error over every direction below 0.5% from
    4 to 12 points per wavelength, where the 7-point scheme's reaches 13%."""
    st = optimal_stencil(4.0, 12.0, ndim=3)
    assert abs(sum(st.lap) - 1) < 1e-12 and abs(sum(st.mass) - 1) < 1e-12
    g, dirs = np.linspace(4.0, 12.0, 9), directions(3, 12)
    assert np.abs(st.phase_error(g, dirs)).max() < 5e-3
    assert np.abs(standard_stencil(3).phase_error(g, dirs)).max() > 0.1


def small_problem(name: str, **kwargs):
    """A small lens problem: ``"2d"``, ``"3d"``, or ``"3d-aniso"`` (unequal spacings and
    layer widths, a source between nodes); returns ``(op, m)``."""
    if name == "2d":
        grid, n_src, stride = PMLGrid((40, 48), (25.0, 25.0), pml=8), 7, 1
    elif name == "3d":
        grid, n_src, stride = PMLGrid((10, 12, 11), (50.0, 50.0, 50.0), pml=4), 2, 3
    else:
        grid = PMLGrid((11, 10, 12), (40.0, 50.0, 60.0), pml=4, top=3, bottom=5, front=2)
        n_src, stride = 2, 3
    v = gaussian_lens(grid.n, min(grid.h), width_x=0.125, width_z=0.25)
    st = optimal_stencil(v.min() / (5.0 * max(grid.h)) * 1000, v.max() / (3.0 * min(grid.h))
                         * 1000, ndim=grid.ndim)
    src, rec = transmission_geometry(grid, n_src, stride)
    if name == "3d-aniso":
        src = (src[0] + 17.0, src[1] + 11.0, src[2] - 7.0)
    op = Helmholtz(grid, [3.0, 5.0], src, rec, st, **kwargs)
    return op, grid.pad(grid.flat(slowness(v)))


@pytest.fixture(scope="module", params=["2d", "3d", "3d-aniso"])
def small_op(request):
    return small_problem(request.param, workers=2, precision="double")


def test_adjoint_identity(small_op):
    op, m = small_op
    rng = np.random.default_rng(0)
    dm = rng.standard_normal(m.size)
    V = rng.standard_normal((1,) + op.data_shape) + 1j * rng.standard_normal((1,) + op.data_shape)
    lhs = np.real(np.sum(np.conj(V) * op.jvp(m, dm)))
    rhs = op.vjp(m, V)[0] @ dm
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs)


def test_jacobian(small_op):
    """The Jacobian's rows against the linearized solves (``jvp``) and the adjoint
    (``vjp``), whole and through a linear ``reduce``."""
    op, m = small_op
    rng = np.random.default_rng(3)
    for f in range(op.freqs.size):
        J = op.jacobian(m, frequency=f)                          # (n_rec, n_src, Ne)
        dm = rng.standard_normal((3, m.size))
        jv = np.stack([op.jvp(m, d)[0, f] for d in dm], axis=-1)
        assert np.abs(J @ dm.T - jv).max() <= 1e-9 * np.abs(jv).max()
        V = np.zeros((1,) + op.data_shape, complex)
        V[0, f] = rng.standard_normal(op.data_shape[1:]) + 1j * rng.standard_normal(
            op.data_shape[1:])
        vjp = op.vjp(m, V)[0]
        assert np.abs(np.real(np.einsum("rs,rsk->k", np.conj(V[0, f]), J)) - vjp).max() \
            <= 1e-9 * np.abs(vjp).max()
        h, w = op.jacobian_factors(m, frequency=f)
        assert np.abs(-h[:, None, :] * w.T[None] - J).max() <= 1e-12 * np.abs(J).max()
        Jr = op.jacobian(m, reduce=lambda rows: rows @ dm.T, frequency=f)
        assert np.abs(Jr - J @ dm.T).max() <= 1e-12 * np.abs(jv).max()


def test_jacobian_single_precision():
    op, m = small_problem("2d", precision="single")
    ref, _ = small_problem("2d", precision="double")
    J, Jd = op.jacobian(m), ref.jacobian(m)
    assert J.dtype == np.complex128
    assert np.abs(J - Jd).max() <= 1e-6 * np.abs(Jd).max()


def test_misfit_hvp(small_op):
    """Hessian-vector products against central differences of the gradient, with residuals
    large enough that the residual's term counts, and their symmetry."""
    op, m = small_op
    rng = np.random.default_rng(4)
    obs = op.data(m)[0]
    m1 = m * (1 + 0.02 * rng.standard_normal(m.size))
    dm = 1e-3 * m.mean() * rng.standard_normal((2, m.size))
    hv = op.misfit_hvp(m1, dm, obs, 0.3)
    eps = 1e-4
    for j in range(2):
        gp = op.misfit(m1 + eps * dm[j], obs, 0.3)[1][0]
        gm = op.misfit(m1 - eps * dm[j], obs, 0.3)[1][0]
        fd = (gp - gm) / (2 * eps)
        assert np.abs(hv[j] - fd).max() <= 1e-5 * np.abs(fd).max()
    assert abs(dm[0] @ hv[1] - dm[1] @ hv[0]) <= 1e-9 * abs(dm[0] @ hv[1])
    gn = op.vjp(m1, op.jvp(m1, dm[:1]) / 0.3 ** 2)[0]           # Gauss-Newton alone
    assert np.abs(hv[0] - gn).max() > 1e-3 * np.abs(gn).max()   # the residual's term counts
    kept = op.misfit_fields(m1, obs, 0.3)                       # the gradient's fields kept
    assert np.allclose(op.misfit_hvp(m1, dm, obs, 0.3, fields=kept), hv, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        op.misfit_hvp(m, dm, obs, 0.3, fields=kept)


def test_misfit_hvp_blocks_and_reuse():
    """Products with sources solved in blocks, and with reused factors, as without."""
    op, m = small_problem("2d", precision="double")
    rng = np.random.default_rng(6)
    obs = op.data(m)[0]
    m1 = m * (1 + 0.02 * rng.standard_normal(m.size))
    dm = 1e-3 * m.mean() * rng.standard_normal((2, m.size))
    ref = op.misfit_hvp(m1, dm, obs, 0.3)
    for kwargs in ({"source_block": 3}, {"reuse_tol": 1e-13, "refine": 1}):
        other, _ = small_problem("2d", precision="double", **kwargs)
        other.misfit(m, obs, 0.3)                               # factors of another model
        kept = other.misfit_fields(m1, obs, 0.3)
        for fields in (None, kept):
            got = other.misfit_hvp(m1, dm, obs, 0.3, fields=fields)
            assert np.abs(got - ref).max() <= 1e-9 * np.abs(ref).max(), kwargs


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
