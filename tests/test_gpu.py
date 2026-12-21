"""The GPU path (cuDSS) against the CPU path, in double and single precision, with
refinement, blocks of sources, reuse, hybrid memory, two devices (the same card twice: the
workstation has one), kept wavefields, the torch layer, and too little memory; skipped
without a GPU or cuDSS."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.test_operator import small_problem


def _cudss_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from helmsolve.solvers.cudss import _nvmath
        _nvmath()
        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _cudss_available(), reason="needs a GPU and cuDSS")


def _close(a, b, rel):
    return np.abs(a - b).max() <= rel * np.abs(b).max()


@pytest.fixture(scope="module", params=["2d", "3d"])
def cpu(request):
    op, m = small_problem(request.param, precision="double")
    rng = np.random.default_rng(0)
    obs = op.data(m)[0]
    m2 = np.stack([m * (1 + 0.02 * rng.standard_normal(m.size)), m])
    return request.param, op, m2, obs, op.misfit(m2, obs, 0.3)


def test_gpu_matches_cpu(cpu):
    name, op, m2, obs, (vc, gc, dc) = cpu
    gpu, _ = small_problem(name, solver="cudss", precision="double")
    vg, gg, dg = gpu.misfit(m2, obs, 0.3)
    assert np.allclose(vg, vc, rtol=1e-9, atol=1e-12)
    assert _close(gg, gc, 1e-9) and _close(dg, dc, 1e-11)
    assert _close(gpu.data(m2), dc, 1e-11)
    V = np.random.default_rng(1).standard_normal(dc.shape) + 1j
    assert _close(gpu.vjp(m2, V), op.vjp(m2, V), 1e-9)
    assert _close(gpu.jvp(m2, m2), op.jvp(m2, m2), 1e-9)
    assert _close(gpu.wavefields(m2[0], 1), op.wavefields(m2[0], 1), 1e-11)
    d, kept = gpu.data(m2, fields=True)
    assert _close(d, dc, 1e-11) and _close(gpu.vjp(m2, V, kept), op.vjp(m2, V), 1e-9)
    mt = torch.tensor(m2, requires_grad=True)
    w = torch.view_as_real(torch.from_numpy(V))
    (gpu(mt) * w).sum().backward()
    assert _close(mt.grad.numpy(), op.vjp(m2, V), 1e-9)
    assert _close(gpu.jacobian(m2[0], frequency=1), op.jacobian(m2[0], frequency=1), 1e-9)
    dm = np.random.default_rng(2).standard_normal((2, m2.shape[1])) * 1e-3
    assert _close(gpu.misfit_hvp(m2[0], dm, obs, 0.3), op.misfit_hvp(m2[0], dm, obs, 0.3), 1e-8)
    kept = gpu.misfit_fields(m2[0], obs, 0.3)
    assert _close(gpu.misfit_hvp(m2[0], dm, obs, 0.3, fields=kept),
                  op.misfit_hvp(m2[0], dm, obs, 0.3), 1e-8)


def test_gpu_options(cpu):
    name, op, m2, obs, (vc, gc, dc) = cpu
    single, _ = small_problem(name, solver="cudss", refine=0)
    _, gs, ds = single.misfit(m2, obs, 0.3)
    assert ds.dtype == np.complex64 and _close(ds, dc, 1e-4) and _close(gs, gc, 1e-3)
    refined, _ = small_problem(name, solver="cudss", refine=2, source_block=2,
                               device=["cuda", "cuda"], gpu_memory="hybrid")
    vr, gr, dr = refined.misfit(m2, obs, 0.3)
    assert np.allclose(vr, vc, rtol=1e-8) and _close(gr, gc, 1e-8) and _close(dr, dc, 1e-10)
    reuse, _ = small_problem(name, solver="cudss", precision="double", reuse_tol=1e-11)
    reuse.misfit(m2[1], obs, 0.3)
    v, g, _ = reuse.misfit(m2[0], obs, 0.3)
    assert reuse.counts["reused"] == 2
    assert np.allclose(v, vc[0], rtol=1e-9) and _close(g, gc[:1], 1e-8)


def test_gpu_too_little_memory(cpu, monkeypatch):
    """A system whose factors need more than the free device memory raises MemoryError once
    planned, and the operator works again once the memory is back."""
    name, op, m2, obs, (vc, gc, dc) = cpu
    gpu, _ = small_problem(name, solver="cudss", precision="double")
    real = torch.cuda.mem_get_info
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (0, real(device)[1]))
    with pytest.raises(MemoryError, match="cuDSS needs"):
        gpu.misfit(m2, obs, 0.3)
    monkeypatch.setattr(torch.cuda, "mem_get_info", real)
    vg, gg, _ = gpu.misfit(m2, obs, 0.3)
    assert np.allclose(vg, vc, rtol=1e-9) and _close(gg, gc, 1e-9)


def test_gpu_single_precision_on_a_large_3d_matrix():
    """cuDSS's single-precision factors of a 3-D matrix large enough for superpanels (64,000
    unknowns), forward and adjoint: their default merging gave a residual of 0.05 here."""
    import scipy.sparse as sp
    from helmsolve import PMLGrid, gaussian_lens, optimal_stencil, points_per_wavelength, slowness
    from helmsolve.assembly import HelmholtzMatrix
    from helmsolve.solvers.cudss import CudssSystem
    n, h = 20, 50.0
    grid = PMLGrid((n,) * 3, (h,) * 3, pml=10)
    v = gaussian_lens((n,) * 3, h, contrast=0.6, width_x=0.125, width_z=0.25, width_y=0.2)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), h, 4.0, 4.0), ndim=3)
    mat = HelmholtzMatrix(grid, st, 4.0)
    values = mat.values(grid.pad(grid.flat(slowness(v))))
    A = sp.csr_matrix((values, mat.indices, mat.indptr), shape=mat.shape)
    b = np.random.default_rng(0).standard_normal((mat.shape[0], 2)) + 0j
    system = CudssSystem(mat.indptr, mat.indices, 2, torch.complex64, "cuda")
    system.factorize(torch.from_numpy(values).cuda())
    for adjoint, M in ((False, A), (True, A.conj().T)):
        x = system.solve(torch.from_numpy(b).to("cuda", torch.complex64), adjoint=adjoint)
        x = x.cpu().numpy().astype(complex)
        assert np.linalg.norm(M @ x - b) / np.linalg.norm(b) < 1e-4
    system.free()
