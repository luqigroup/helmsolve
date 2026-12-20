"""The operator against the Julia code SVGDADMMSampler.jl
(``tests/data/julia_reference.jl``): stencil, matrix, source placement and data."""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sp

from helmsolve import Helmholtz, PMLGrid, optimal_stencil, points_per_wavelength
from helmsolve.acquisition import placement, ricker_spectrum, transmission_geometry
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.models import gaussian_lens, slowness

DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def small():
    r = np.load(os.path.join(DATA, "julia_small.npz"))
    grid = PMLGrid((40, 48), (25.0, 25.0), pml=8)
    v = r["v_true"]
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 25.0, 4.0, 4.0))
    return r, grid, v, st


def test_stencil_and_matrix(small):
    r, grid, v, st = small
    assert np.allclose([st.b, st.c, st.d, st.e], r["stencil"], atol=1e-10)
    A = HelmholtzMatrix(grid, st, 4.0)(grid.pad(grid.flat(slowness(v))))
    ref = sp.csr_matrix((r["A"], (r["A_row"], r["A_col"])), shape=A.shape)
    assert A.nnz == ref.nnz
    assert abs(A - ref).max() <= 1e-12 * abs(ref).max()


def test_sources_and_data(small):
    r, grid, v, st = small
    src, rec = transmission_geometry(grid, n_sources=7)
    S = ricker_spectrum(4.0, 6.0) * placement(grid, *src).toarray()
    ref = np.zeros(S.shape)
    ref[r["S_row"], r["S_col"]] = r["S"]
    # the reference's Kaiser window uses a polynomial approximation of I0 (about 1e-7)
    assert np.abs(S - ref).max() <= 1e-6 * np.abs(ref).max()
    op = Helmholtz(grid, [4.0], src, rec, st, precision="double")
    d = op.data(grid.pad(grid.flat(slowness(v))))[0, 0]
    assert np.abs(d - r["d"]).max() <= 1e-6 * np.abs(r["d"]).max()


def test_lens_data():
    r = np.load(os.path.join(DATA, "julia_lens.npz"))
    grid = PMLGrid((200, 200), (10.0, 10.0), pml=20)
    v = gaussian_lens()
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 10.0, 4.0, 4.0))
    assert np.allclose([st.b, st.c, st.d, st.e], r["stencil"], atol=1e-7)
    op = Helmholtz(grid, [4.0], *transmission_geometry(grid), st, precision="double")
    d = op.data(grid.pad(grid.flat(slowness(v))))[0, 0]
    assert np.abs(d - r["d"]).max() <= 1e-9 * np.abs(r["d"]).max()
