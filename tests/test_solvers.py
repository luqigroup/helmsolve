"""The solver options against double-precision SuperLU: single precision and its refinement,
blocks of sources, reuse of factors, PARDISO, the float32 torch layer, the layer without kept
wavefields, a failing worker, the names kept from 0.2.0, and the misfit over processes."""

from __future__ import annotations

import os
import socket
import time

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

import helmsolve
from helmsolve import Helmholtz, PMLGrid, Stencil
from helmsolve.distributed import misfit as distributed_misfit
from tests.test_operator import small_problem


def _pardiso_available() -> bool:
    try:
        from helmsolve.solvers.pardiso import _pydiso
        _pydiso()
        return True
    except ImportError:
        return False


def _reference(name):
    op, m = small_problem(name, precision="double")
    rng = np.random.default_rng(3)
    obs = op.data(m)[0]
    m2 = np.stack([m * (1 + 0.02 * rng.standard_normal(m.size)), m])
    return op, m2, obs, op.misfit(m2, obs, 0.3)


@pytest.fixture(scope="module", params=["2d", "3d"])
def reference(request):
    return (request.param,) + _reference(request.param)


def _close(a, b, rel):
    return np.abs(a - b).max() <= rel * np.abs(b).max()


def test_single_precision_and_refinement(reference):
    name, _, m2, obs, (v, g, d) = reference
    single, _ = small_problem(name, refine=0)
    vs, gs, ds = single.misfit(m2, obs, 0.3)
    assert ds.dtype == np.complex64 and _close(ds, d, 1e-4) and _close(gs, g, 1e-3)
    default, _ = small_problem(name)
    assert default.refine == 1 and small_problem(name, precision="double")[0].refine == 0
    vo, go, do = default.misfit(m2, obs, 0.3)
    assert do.dtype == np.complex128 and _close(do, d, 1e-8) and _close(go, g, 1e-6)
    refined, _ = small_problem(name, refine=2)
    vr, gr, dr = refined.misfit(m2, obs, 0.3)
    assert dr.dtype == np.complex128 and _close(dr, d, 1e-10) and _close(gr, g, 1e-8)
    assert np.allclose(vr, v, rtol=1e-8)


def test_source_blocks(reference):
    name, _, m2, obs, (v, g, d) = reference
    op, _ = small_problem(name, precision="double", source_block=3)
    vb, gb, db = op.misfit(m2, obs, 0.3)
    assert np.allclose(vb, v, rtol=1e-12) and _close(gb, g, 1e-11) and _close(db, d, 1e-12)
    V = np.random.default_rng(4).standard_normal(d.shape) + 0j
    ref, _ = small_problem(name, precision="double")
    assert _close(op.vjp(m2, V), ref.vjp(m2, V), 1e-11)
    assert _close(op.jvp(m2, m2), ref.jvp(m2, m2), 1e-11)


def test_reuse(reference):
    name, ref, m2, obs, _ = reference
    op, _ = small_problem(name, precision="double", reuse_tol=1e-11)
    op.misfit(m2[1], obs, 0.3)
    assert op.counts["factorizations"] == 2 and op.counts["reused"] == 0
    near = m2[1] * (1 + 1e-3 * np.cos(np.arange(m2.shape[1])))
    v, g, d = op.misfit(near, obs, 0.3)
    vr, gr, dr = ref.misfit(near, obs, 0.3)
    assert op.counts["reused"] == 2 and op.counts["refactorizations"] == 0
    assert np.allclose(v, vr, rtol=1e-9) and _close(g, gr, 1e-8) and _close(d, dr, 1e-10)
    far = m2[1] * 2.0
    v, g, d = op.misfit(far, obs, 0.3)
    vr, gr, dr = ref.misfit(far, obs, 0.3)
    assert op.counts["refactorizations"] >= 1
    assert np.allclose(v, vr, rtol=1e-9) and _close(g, gr, 1e-8)
    chains, _ = small_problem(name, precision="double", reuse_tol=1e-11, workers=2)
    chains.misfit(m2, obs, 0.3)
    near = m2 * (1 + 1e-3 * np.cos(np.arange(m2.shape[1])))
    v, g, d = chains.misfit(near, obs, 0.3)
    vr, gr, dr = ref.misfit(near, obs, 0.3)
    assert chains.counts["reused"] == 4 and chains.counts["refactorizations"] == 0
    assert np.allclose(v, vr, rtol=1e-9) and _close(g, gr, 1e-8) and _close(d, dr, 1e-10)


@pytest.mark.skipif(not _pardiso_available(), reason="needs pydiso and MKL")
def test_pardiso(reference):
    name, _, m2, obs, (v, g, d) = reference
    op, _ = small_problem(name, solver="pardiso", precision="double", workers=2, threads=1)
    vp, gp, dp = op.misfit(m2, obs, 0.3)
    assert np.allclose(vp, v, rtol=1e-9) and _close(gp, g, 1e-9) and _close(dp, d, 1e-11)
    single, _ = small_problem(name, solver="pardiso", refine=0)
    vs, gs, ds = single.misfit(m2, obs, 0.3)
    assert _close(ds, d, 1e-4) and _close(gs, g, 1e-3)
    options, _ = small_problem(name, solver="pardiso", refine=2, source_block=2,
                               reuse_tol=1e-13, workers=2, threads=1)
    options.misfit(m2, obs, 0.3)
    near = m2 * (1 + 1e-4 * np.cos(np.arange(m2.shape[1])))
    vo, go, do = options.misfit(near, obs, 0.3)
    vr, gr, dr = small_problem(name, precision="double")[0].misfit(near, obs, 0.3)
    assert options.counts["reused"] == 4
    assert np.allclose(vo, vr, rtol=1e-9) and _close(go, gr, 1e-8) and _close(do, dr, 1e-10)


def test_layer_float32(reference):
    name, ref, m2, _, _ = reference
    op, _ = small_problem(name)
    mt = torch.tensor(m2, dtype=torch.float32, requires_grad=True)
    w = torch.randn((2,) + op.data_shape + (2,), dtype=torch.float32)
    out = op(mt)
    assert out.dtype == torch.float32
    (out * w).sum().backward()
    assert mt.grad.dtype == torch.float32
    V = w.double().numpy()[..., 0] + 1j * w.double().numpy()[..., 1]
    assert _close(mt.grad.double().numpy(), ref.vjp(m2.astype(np.float32), V), 1e-3)


def test_layer_without_kept_fields(reference):
    name, _, m2, _, _ = reference
    grads = []
    for keep in (True, False):
        op, _ = small_problem(name, precision="double", keep_fields=keep)
        mt = torch.tensor(m2, requires_grad=True)
        w = torch.randn((2,) + op.data_shape + (2,), dtype=torch.float64,
                        generator=torch.Generator().manual_seed(0))
        (op(mt) * w).sum().backward()
        grads.append(mt.grad.numpy())
    assert _close(grads[1], grads[0], 1e-12)


def test_reuse_needs_double_residuals():
    with pytest.raises(ValueError, match="reuse_tol"):
        small_problem("2d", refine=0, reuse_tol=1e-6)


def test_failing_worker_waits_for_the_others():
    op, m = small_problem("2d", precision="double", workers=2)
    done = []

    def body(be, system):
        if system.b == 0:
            raise RuntimeError("worker 0 failed")
        time.sleep(0.5)
        done.append(system.b)
    with pytest.raises(RuntimeError, match="worker 0 failed"):
        op._run(body, np.stack([m, m]), [(0, 0), (1, 0)])
    assert done == [1]
    op.close()
    assert np.isfinite(op.data(m)).all()


def test_names_kept_from_0_2_0():
    assert helmsolve.Helmholtz2D is Helmholtz
    st = Stencil.from_2d(0.6, 0.7, 0.2, 0.1)
    assert (st.b, st.c, st.d, st.e) == (0.6, 0.7, 0.2, 0.1)
    grid = PMLGrid((10, 12), (10.0, 10.0), pml=4, top=2)
    assert (grid.top, grid.bottom, grid.left, grid.right) == (2, 4, 4, 4)
    with pytest.raises(AttributeError):
        grid.front
    from helmsolve import transmission_geometry
    op = Helmholtz(grid, [3.0], *transmission_geometry(grid, 3), st, 6.0, "superlu", 2)
    assert op.workers == 2 and op.solver == "superlu"


def _distributed_worker(rank, size, port, name, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=size)
    op, m2, obs, _ = _reference(name)
    v, g, d = distributed_misfit(op, m2, obs, 0.3)
    out[rank] = (v, g, d)
    torch.distributed.destroy_process_group()


def test_distributed():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = mp.get_context("spawn").Manager().dict()
    mp.spawn(_distributed_worker, args=(2, port, "2d", out), nprocs=2)
    _, _, _, (v, g, d) = _reference("2d")
    for rank in range(2):
        vd, gd, dd = out[rank]
        assert np.allclose(vd, v, rtol=1e-12) and _close(gd, g, 1e-12) and _close(dd, d, 1e-12)
