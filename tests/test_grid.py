"""The grid's maps and the placement of points, in 2-D and 3-D."""

from __future__ import annotations

import numpy as np
import pytest

from helmsolve import PMLGrid, placement
from helmsolve.acquisition import _weights


@pytest.mark.parametrize("n,h", [((7, 5), (10.0, 12.0)), ((4, 5, 6), (10.0, 20.0, 30.0))])
def test_grid_maps(n, h):
    grid = PMLGrid(n, h, pml=2, right=3)
    rng = np.random.default_rng(0)
    field = rng.standard_normal((2,) + n)
    v = grid.flat(field)
    assert np.array_equal(v[1], field[1].ravel(order="F"))         # z fastest
    assert np.array_equal(grid.unflat(v), field)
    assert np.array_equal(grid.cut(grid.pad(v)), v)
    me = rng.standard_normal(grid.size_extended)
    assert abs(me @ grid.pad(v[0]) - grid.pad_adjoint(me) @ v[0]) < 1e-12
    ext = grid.unflat(grid.pad(v[0]), extended=True)
    inner = tuple(slice(a, a + k) for (a, _), k in zip(grid.layers, n))
    assert np.array_equal(ext[inner], field[0])
    assert np.array_equal(ext[0], ext[1])                            # copied into the layer


def test_placement_3d():
    """A point on a node takes that node alone; one between nodes the product of the axes'
    windowed-sinc weights, which sum to one."""
    grid = PMLGrid((9, 10, 11), (10.0, 10.0, 10.0), pml=3)
    on = placement(grid, [40.0], [20.0], [70.0]).toarray()[:, 0]
    k = np.ravel_multi_index((4 + 3, 2 + 3, 7 + 3), grid.ne, order="F")
    assert on[k] == 1.0 and on.sum() == 1.0
    off = grid.unflat(placement(grid, [43.0], [27.5], [61.0]).toarray()[:, 0], extended=True)
    wz = _weights(4.3 + 3, grid.ne[0], 4, 6.31)
    wx = _weights(2.75 + 3, grid.ne[1], 4, 6.31)
    wy = _weights(6.1 + 3, grid.ne[2], 4, 6.31)
    expect = np.zeros(grid.ne)
    expect[np.ix_(wz[0], wx[0], wy[0])] = wz[1][:, None, None] * wx[1][None, :, None] * wy[1]
    assert np.allclose(off, expect, atol=1e-15) and abs(off.sum() - 1) < 1e-12
