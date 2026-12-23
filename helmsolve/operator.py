"""The frequency-domain acoustic forward map, its adjoint and its linearization, on CPU or
GPU, in single or double precision.

For a squared-slowness model ``m`` (s^2/km^2) on the extended grid, at each frequency ``f``
the wavefields of the sources solve ``A_f(m) U = w(f) S`` (:mod:`helmsolve.assembly`), with
``S`` the sources' injection and ``w(f)`` the source spectrum
(:func:`helmsolve.acquisition.ricker_spectrum`), and the data are ``D_f = R U``, ``(n_rec,
n_src)`` complex.

**Gradient.** For a real loss ``L`` with ``dL = Re sum conj(V) dD`` (``V`` the complex
cotangent of the data; for ``L = 0.5 sum |(D - D_obs) / sd|^2`` over real and imaginary
parts, ``V = (D - D_obs) / sd^2``), ``dU = -A^-1 (dA[dm] U)`` and ``dA[dm] u = omega^2 c (B
u) dm`` give

    dL/dm = -Re omega^2 c * sum_sources conj(Lambda) * (B U),     A^H Lambda = R^T V,

with one factorization per model and frequency: the adjoint solves use ``A``'s factors.

**Precision.** ``precision="single"`` (the default) factors and solves in complex64,
``"double"`` in complex128. With ``refine=k`` (by default 1 in single precision and 0 in
double) every solve is followed by ``k`` steps of iterative refinement, ``x += A^-1 (b - A
x)`` with the factors still in single precision and the residual in double, and the
wavefields and data are kept in double. So by default the factors take single precision's
memory and time, and each solve costs one more triangular solve and one product with ``A``.

**Memory.** The sources go through the solves in blocks of ``source_block`` (all at once by
default), so the wavefields of one block are in memory at a time and the gradient's adjoint
fields of a block are contracted as soon as they are solved. ``keep_fields`` says whether the
torch layer keeps the forward wavefields for its backward pass, and ``gpu_memory="hybrid"``
keeps cuDSS's factors in host memory.

**Accuracy.** On the 2-D lens example at its noise level (``1e-5`` of the largest datum)
the error of single-precision solves is about the noise: near the true model, without
refinement, the data are off by about 0.7 noise standard deviations, the misfit by half its
value, and the gradient is rounding (off by several times its norm), so that it is not the
gradient of the returned misfit. One refinement step brings the data to ``1e-5`` of the
noise and the gradient to a relative error of about ``1e-4``, two steps to double
precision's accuracy. ``refine=0`` is for noise well above single precision's error.

**Reuse.** With ``reuse_tol``, the factors of the last model factored for each row of ``m``
and each frequency are kept, and the next model of that row (the next step of the same
chain, in a sampler) is solved at that frequency by iterative refinement against the new
matrix with the old factors, until the residual is below ``reuse_tol`` times the right-hand
side's (at most ``reuse_steps`` steps, stopping early if it grows); otherwise the new model
is factored. For the small steps of a sampler a few solves then replace a factorization.
The errors of the data and above all of the gradient can be orders of magnitude above
``reuse_tol``, so for the results to be the same function of the model as those of fresh
factors, set ``reuse_tol`` at the residual those reach: about ``1e-10`` with one refinement
step and ``1e-14`` with two. Reuse needs the residual in double, so it is refused in single
precision without refinement. :attr:`Helmholtz.counts` counts the factorizations, the
attempted reuses (``"reused"``) and the reuses that ended in a factorization
(``"refactorizations"``); the kept factors take the memory of one factorization per row and
frequency.

**Parallelism.** On the CPU, ``workers`` threads share the (model, frequency) pairs, each
factorization on one core (SuperLU) or on ``threads`` cores (PARDISO). On GPUs, ``device``
may name several, and the pairs are spread over them. Across processes and nodes,
:mod:`helmsolve.distributed`.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import torch

from helmsolve.acquisition import placement, ricker_spectrum
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.grid import PMLGrid
from helmsolve.layer import apply
from helmsolve.stencil import Stencil

SOLVERS = ("superlu", "pardiso", "cudss")
PRECISIONS = {"single": np.complex64, "double": np.complex128}
GPU_MEMORY = ("device", "hybrid")


class _Slot:
    """The factors one worker keeps (for one row of ``m`` and one frequency, with
    reuse)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.factor = None


class _System:
    """``A(m)`` at frequency ``f`` on a backend, its factors in ``slot`` (those of an earlier
    model when the operator reuses them) and its solves."""

    def __init__(self, op, be, b: int, f: int, m, slot: _Slot) -> None:
        self.op, self.be, self.b, self.f, self.slot = op, be, b, f, slot
        self.values = be.values(f, m)
        self._apply = None
        self.fresh = op.reuse_tol is None or slot.factor is None
        if self.fresh:
            op._count("factorizations")
            be.factorize(self.values, slot)
        else:
            op._count("reused")

    def apply(self, x, adjoint: bool = False):
        if self._apply is None:
            self._apply = self.be.operator(self.values)
        return self._apply(x, adjoint)

    def solve(self, rhs, adjoint: bool = False):
        """``A^-1 rhs`` (``A^-H rhs`` with ``adjoint``), refined (module docstring)."""
        be, op = self.be, self.op
        x = be.solve(self.slot, rhs, adjoint)
        if self.fresh:
            for _ in range(op.refine):
                x += be.solve(self.slot, rhs - self.apply(x, adjoint), adjoint)
            return x
        target, last = op.reuse_tol * be.norm(rhs), math.inf
        for step in range(op.reuse_steps + 1):
            r = rhs - self.apply(x, adjoint)
            err = be.norm(r)
            if err <= target:
                return x
            if err >= last or step == op.reuse_steps:
                break
            last = err
            x += be.solve(self.slot, r, adjoint)
        op._count("refactorizations")
        self.fresh = True
        be.factorize(self.values, self.slot)
        return self.solve(rhs, adjoint)


class Helmholtz:
    """The map ``m`` (``(B, Ne)`` or ``(Ne,)``, extended grid) to data ``(B, n_freq,
    n_rec, n_src)`` complex. Calling it is a torch layer returning the data as ``(..., 2)``
    (real and imaginary parts), whose backward pass is the adjoint; when ``m`` requires a
    gradient and ``keep_fields`` is set, the forward pass keeps the wavefields (``Ne x
    n_src`` complex per model and frequency) so that the backward pass solves only the
    adjoint.

    Args:
        grid: The :class:`PMLGrid`.
        frequencies: Frequencies (Hz).
        sources, receivers: Coordinate arrays in metres (physical grid), ``(z, x)`` or
            ``(z, x, y)``.
        stencil: The weights (:func:`helmsolve.stencil.optimal_stencil`).
        f_peak: Peak frequency of the Ricker spectrum that scales the sources.
        solver: ``"superlu"`` or ``"pardiso"`` (CPU), or ``"cudss"`` (GPU).
        precision: ``"single"`` or ``"double"`` (module docstring).
        refine: Refinement steps after each solve, with the residual in double (by
            default one in single precision, none in double; module docstring,
            "Accuracy").
        source_block: Sources per solve (all by default).
        workers: Threads over (model, frequency) pairs on the CPU.
        threads: PARDISO's threads per factorization.
        device: The GPU, or a list of GPUs, of ``solver="cudss"``.
        gpu_memory: ``"device"``, or ``"hybrid"`` to keep cuDSS's factors in host memory.
        reuse_tol, reuse_steps: Reuse of factors for nearby models (module docstring).
        keep_fields: Whether the torch layer keeps the forward wavefields.
    """

    def __init__(self, grid: PMLGrid, frequencies, sources, receivers, stencil: Stencil,
                 f_peak: float = 6.0, solver: str = "superlu", workers: int = 1,
                 device="cuda", keep_fields: bool = True, *, precision: str = "single",
                 refine: int | None = None, source_block: int | None = None,
                 threads: int | None = None, gpu_memory: str = "device",
                 reuse_tol: float | None = None, reuse_steps: int = 10) -> None:
        if solver not in SOLVERS:
            raise ValueError(f"solver in {SOLVERS}; got {solver!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision in {tuple(PRECISIONS)}; got {precision!r}")
        if gpu_memory not in GPU_MEMORY:
            raise ValueError(f"gpu_memory in {GPU_MEMORY}; got {gpu_memory!r}")
        refine = (1 if precision == "single" else 0) if refine is None else refine
        if int(workers) < 1 or int(refine) < 0 or int(reuse_steps) < 0:
            raise ValueError(f"need workers >= 1, refine >= 0 and reuse_steps >= 0; got "
                             f"{workers!r}, {refine!r}, {reuse_steps!r}")
        if solver == "cudss" and int(workers) != 1:
            raise ValueError("workers is for the CPU solvers; give device several GPUs")
        if threads is not None and solver != "pardiso":
            raise ValueError("threads is PARDISO's; SuperLU factors on one core")
        if reuse_tol is not None and not reuse_tol > 0:
            raise ValueError(f"reuse_tol must be positive; got {reuse_tol!r}")
        if reuse_tol is not None and precision == "single" and int(refine) == 0:
            raise ValueError("reuse_tol needs the residual in double precision: set "
                             "refine >= 1 or precision='double'")
        self.freqs = np.atleast_1d(np.asarray(frequencies, float))
        if self.freqs.ndim != 1 or np.any(self.freqs <= 0):
            raise ValueError(f"frequencies must be positive; got {frequencies!r}")
        self.grid, self.stencil, self.solver = grid, stencil, solver
        self.precision, self.refine = precision, int(refine)
        self.workers, self.threads = int(workers), threads
        self.gpu_memory, self.keep_fields = gpu_memory, bool(keep_fields)
        self.reuse_tol, self.reuse_steps = reuse_tol, int(reuse_steps)
        self.mats = [HelmholtzMatrix(grid, stencil, self.freqs[0])]
        self.mats += [HelmholtzMatrix(grid, stencil, f, shared=self.mats[0])
                      for f in self.freqs[1:]]
        self.inject = placement(grid, *sources)
        self.weights = np.array([ricker_spectrum(f, f_peak) for f in self.freqs])
        self.R = placement(grid, *receivers).T.tocsr()
        n_src = self.inject.shape[1]
        self.data_shape = (self.freqs.size, self.R.shape[0], n_src)
        self.block = n_src if source_block is None else max(1, min(int(source_block), n_src))
        self._blocks = [slice(a, min(a + self.block, n_src)) for a in range(0, n_src, self.block)]
        work = PRECISIONS[precision]
        self.dtypes = (np.complex128 if self.refine else work, work)
        self.counts = Counter()
        self._count_lock, self._slot_lock = threading.Lock(), threading.Lock()
        self._slots, self._pool = {}, None
        if solver == "cudss":
            from helmsolve.gpu import GpuBackend
            devices = ([device] if isinstance(device, (str, int, torch.device))
                       else list(device))
            self._lanes = [GpuBackend(self, d) for d in devices]
        else:
            from helmsolve.cpu import CpuBackend
            self._lanes = [CpuBackend(self)] * self.workers

    def __call__(self, m: torch.Tensor) -> torch.Tensor:
        return apply(self, m)

    def close(self) -> None:
        """Free the threads and then the kept factors (the operator stays usable)."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        with self._slot_lock:
            self._slots = {}
        for be in set(self._lanes):
            be.close()

    def __enter__(self) -> Helmholtz:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def n_model(self) -> int:
        return self.grid.size_extended

    @property
    def complex_dtype(self):
        """The dtype of the data and wavefields: complex128 with ``refine`` or in double
        precision, complex64 otherwise."""
        return self.dtypes[0]

    def _count(self, key: str) -> None:
        with self._count_lock:
            self.counts[key] += 1

    def _check(self, m) -> np.ndarray:
        m = np.atleast_2d(np.asarray(m, float))
        if m.ndim != 2 or m.shape[1] != self.n_model or not np.isfinite(m).all():
            raise ValueError(f"m must be finite with shape (B, {self.n_model}); got {m.shape}")
        return m

    def _tasks(self, B: int) -> list[tuple[int, int]]:
        return [(b, f) for b in range(B) for f in range(self.freqs.size)]

    def _run(self, body, m: np.ndarray, tasks: list):
        """``body(backend, system)`` for every ``(b, f)`` in ``tasks``, results in order.
        Lane ``i`` (a GPU, or a CPU worker) takes tasks ``i, i + L, ...`` in turn, each
        with the factors of its own slot."""
        lanes = len(self._lanes)

        def lane_run(i):
            return [self._one(i, t, body, m) for t in tasks[i::lanes]]
        if lanes == 1 or len(tasks) <= 1:
            return [self._one(0, t, body, m) for t in tasks]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(lanes)
        futures = [self._pool.submit(lane_run, i) for i in range(lanes)]
        wait(futures)                   # every lane ends before an error is raised
        out = [None] * len(tasks)
        for i, fut in enumerate(futures):
            out[i::lanes] = fut.result()
        return out

    def _one(self, lane: int, task: tuple[int, int], body, m: np.ndarray):
        be, (b, f) = self._lanes[lane], task
        key = (lane,) if self.reuse_tol is None else (lane, b, f)
        with self._slot_lock:
            slot = self._slots.setdefault(key, _Slot())
        with slot.lock:
            system = _System(self, be, b, f, be.prepare(m[b]), slot)
            try:
                return body(be, system)
            finally:
                if self.reuse_tol is None:
                    be.release(slot)

    def wavefields(self, m, frequency: int = 0) -> np.ndarray:
        """Wavefields of every source at one model ``(Ne,)`` and frequency index, ``(Ne,
        n_src)`` complex (numpy, grid order)."""
        m = self._check(m)
        if m.shape[0] != 1:
            raise ValueError(f"one model at a time; got {m.shape[0]}")

        def body(be, sys):
            return be.out(be.concat([sys.solve(be.sources(sys.f, c)) for c in self._blocks]))
        return self._run(body, m, [(0, int(frequency))])[0]

    def data(self, m, fields: bool = False):
        """Complex data ``(B, n_freq, n_rec, n_src)``; with ``fields``, also the wavefields
        as an opaque dict for :meth:`vjp`."""
        m = self._check(m)

        def body(be, sys):
            us, ds = [], []
            for cols in self._blocks:
                u = sys.solve(be.sources(sys.f, cols))
                ds.append(be.host(be.record(u)))
                if fields:
                    us.append(u)
            return (be.concat(us) if fields else None), np.concatenate(ds, axis=1)

        tasks = self._tasks(m.shape[0])
        out = np.empty((m.shape[0],) + self.data_shape, self.complex_dtype)
        kept = {}
        for t, (u, d) in zip(tasks, self._run(body, m, tasks)):
            out[t] = d
            if fields:
                kept[t] = u
        return (out, kept) if fields else out

    def misfit(self, m, observed, sd, grad: bool = True):
        """``0.5 sum |(D(m) - observed) / sd|^2`` over the real and imaginary parts of
        every datum, per row of ``m`` ``(B, Ne)``, with its gradient and the data, fused:
        per sample, frequency and block of sources the forward solves, the residual, the
        adjoint solves and the contraction, with one factorization. ``observed`` has the
        data's shape (complex), ``sd`` broadcasts to it. Returns ``(values (B,), grads (B,
        Ne) or None, data (B, *data_shape))``."""
        m = self._check(m)
        return self._misfit(m, observed, sd, grad, self._tasks(m.shape[0]))

    def _misfit(self, m, observed, sd, grad, tasks):
        obs = np.broadcast_to(np.asarray(observed, complex), self.data_shape)
        sd = np.broadcast_to(np.asarray(sd, float), self.data_shape)

        def body(be, sys):
            o, s = be.array(obs[sys.f]), be.array(sd[sys.f])
            value, g, ds = 0.0, (be.zeros() if grad else None), []
            for cols in self._blocks:
                u = sys.solve(be.sources(sys.f, cols))
                d = be.record(u)
                res = (d - o[:, cols]) / s[:, cols]
                value += 0.5 * be.sumsq(res)
                ds.append(be.host(d))
                if grad:
                    lam = sys.solve(be.spread(res / s[:, cols]), adjoint=True)
                    g += be.contract(sys.f, lam, u)
            return value, (be.out(g) if grad else None), np.concatenate(ds, axis=1)

        B = m.shape[0]
        values = np.zeros(B)
        data = np.zeros((B,) + self.data_shape, self.complex_dtype)
        grads = np.zeros(m.shape) if grad else None
        for (b, f), (v, g, d) in zip(tasks, self._run(body, m, tasks)):
            values[b] += v
            data[b, f] = d
            if grad:
                grads[b] += g
        return values, grads, data

    def misfit_fields(self, m, observed, sd) -> dict:
        """The forward and adjoint fields ``u`` and ``lam`` of :meth:`misfit`'s gradient at
        one model ``(Ne,)``, per frequency, as an opaque dict for :meth:`misfit_hvp`: one
        factorization and ``2 n_src`` solves per frequency, ``2 Ne n_src`` complex numbers
        kept per frequency."""
        m, obs, sd = self._hvp_args(m, observed, sd)

        def body(be, sys):
            o, s = be.array(obs[sys.f]), be.array(sd[sys.f])
            us, lams = [], []
            for cols in self._blocks:
                u = sys.solve(be.sources(sys.f, cols))
                lams.append(sys.solve(be.spread((be.record(u) - o[:, cols]) / s[:, cols] ** 2),
                                      adjoint=True))
                us.append(u)
            return be.concat(us), be.concat(lams)

        tasks = [(0, f) for f in range(self.freqs.size)]
        return {"model": m[0].copy(), **dict(zip(tasks, self._run(body, m, tasks)))}

    def _hvp_args(self, m, observed, sd):
        m = self._check(m)
        if m.shape[0] != 1:
            raise ValueError(f"one model at a time; got {m.shape[0]}")
        return (m, np.broadcast_to(np.asarray(observed, complex), self.data_shape),
                np.broadcast_to(np.asarray(sd, float), self.data_shape))

    def misfit_hvp(self, m, dm, observed, sd, fields: dict | None = None) -> np.ndarray:
        """Products of the Hessian of :meth:`misfit` at one model ``(Ne,)`` with the
        directions ``dm`` ``(k, Ne)``, ``(k, Ne)``, by second-order adjoints: with ``u`` and
        ``lam`` the forward and adjoint fields of the gradient (module docstring), for each
        direction ``du = A^-1 (-dA[dm] u)``, ``A^H dlam = R^T (R du) / sd^2 - dA[dm]^H lam``,
        and the gradient's derivative

            dg = -Re omega^2 c * sum_sources (conj(dlam) * (B u) + conj(lam) * (B du)),

        the Gauss-Newton term and the residual's term together. One factorization per
        frequency, ``2 n_src`` solves for ``u`` and ``lam`` (none with ``fields`` from
        :meth:`misfit_fields` at the same model, the same ``observed`` and ``sd``) and ``2
        n_src`` per direction; a product by differences of two gradients takes two
        factorizations and ``4 n_src``."""
        m, obs, sd = self._hvp_args(m, observed, sd)
        dm = np.atleast_2d(np.asarray(dm, float))
        if dm.shape[1] != self.n_model:
            raise ValueError(f"dm must have shape (k, {self.n_model}); got {dm.shape}")
        if fields is not None and not np.array_equal(fields["model"], m[0]):
            raise ValueError("fields are of another model")

        def body(be, sys):
            o, s = be.array(obs[sys.f]), be.array(sd[sys.f])
            dms = [be.model(d) for d in dm]
            out = [be.zeros() for _ in dms]
            kept = None if fields is None else [be.adopt(x) for x in fields[sys.b, sys.f]]
            for cols in self._blocks:
                s2 = s[:, cols] ** 2
                if kept is None:
                    u = sys.solve(be.sources(sys.f, cols))
                    lam = sys.solve(be.spread((be.record(u) - o[:, cols]) / s2), adjoint=True)
                else:
                    u, lam = kept[0][:, cols], kept[1][:, cols]
                for j, d in enumerate(dms):
                    du = sys.solve(be.linear_source(sys.f, u, d))
                    rhs = be.spread(be.record(du) / s2) + be.linear_source_adjoint(sys.f, lam, d)
                    dlam = sys.solve(rhs, adjoint=True)
                    out[j] += be.contract(sys.f, dlam, u) + be.contract(sys.f, lam, du)
            return np.stack([be.out(v) for v in out])

        tasks = [(0, f) for f in range(self.freqs.size)]
        return sum(self._run(body, m, tasks))

    def vjp(self, m, V, fields: dict | None = None) -> np.ndarray:
        """``J^T V`` ``(B, Ne)`` for the complex cotangent ``V`` ``(B, *data_shape)``
        (module docstring); ``fields`` from :meth:`data` saves the forward solves."""
        m = self._check(m)
        V = np.asarray(V, complex).reshape((m.shape[0],) + self.data_shape)

        def body(be, sys):
            v, g = be.array(V[sys.b, sys.f]), be.zeros()
            u_all = None if fields is None else be.adopt(fields[sys.b, sys.f])
            for cols in self._blocks:
                u = sys.solve(be.sources(sys.f, cols)) if u_all is None else u_all[:, cols]
                g += be.contract(sys.f, sys.solve(be.spread(v[:, cols]), adjoint=True), u)
            return be.out(g)

        out = np.zeros(m.shape)
        tasks = self._tasks(m.shape[0])
        for (b, _), g in zip(tasks, self._run(body, m, tasks)):
            out[b] += g
        return out

    def jacobian_factors(self, m, frequency: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The two factors of the Jacobian at one model ``(Ne,)`` and frequency index, ``h``
        ``(n_rec, Ne)`` and ``w`` ``(Ne, n_src)`` complex, with ``J[(r, s), :] = -h[r] *
        w[:, s]`` (:meth:`jacobian`): for a caller that forms or reduces the rows itself,
        on a GPU say."""
        m = self._check(m)
        if m.shape[0] != 1:
            raise ValueError(f"one model at a time; got {m.shape[0]}")
        f = int(frequency)
        n_rec = self.data_shape[1]

        def body(be, sys):
            u = be.out(be.concat([sys.solve(be.sources(sys.f, c)) for c in self._blocks]))
            h = []
            for a in range(0, n_rec, self.block):
                e = np.zeros((n_rec, min(self.block, n_rec - a)))
                e[np.arange(a, a + e.shape[1]), np.arange(e.shape[1])] = 1.0
                h.append(be.out(sys.solve(be.spread(be.array(e)), adjoint=True)))
            return np.asarray(u, np.complex128), np.conj(np.concatenate(h, axis=1)).T

        u, h = self._run(body, m, [(0, f)])[0]                  # (Ne, n_src), (n_rec, Ne)
        return h, self.mats[f].model_derivative(u)              # omega^2 c (B u)

    def jacobian(self, m, reduce=None, frequency: int = 0) -> np.ndarray:
        """The Jacobian of the data at one model ``(Ne,)`` and frequency index. Since ``A(m)
        = DEL + diag(omega^2 c m) B`` (:mod:`helmsolve.assembly`), the row of datum ``(r,
        s)`` is

            J[(r, s), :] = -omega^2 c * h_r * (B u_s),     h_r = A^-T R^T e_r,

        ``u_s`` the wavefield of source ``s`` and ``h_r = conj(A^-H R^T e_r)`` (``R`` is
        real) the field of a unit datum at receiver ``r``: one factorization, ``n_src``
        forward and ``n_rec`` adjoint solves, where a column at a time by :meth:`jvp` takes
        ``2 n_src`` solves a column. ``reduce``, a linear map from ``(n_rec, Ne)`` real
        arrays to ``(n_rec, p)``, is applied to the real and the imaginary parts of each
        source's rows in turn, so that the ``n_rec n_src Ne`` entries are never held at
        once. Returns ``(n_rec, n_src, p)`` complex128 (``p = Ne`` without ``reduce``)."""
        n_rec, n_src = self.data_shape[1:]
        h, du = self.jacobian_factors(m, frequency)
        if reduce is None:
            return -h.astype(np.complex128)[:, None, :] * du.T[None]
        # rows = -h du_s = -(hr a - hi b) - i (hr b + hi a), du_s = a + i b, in real buffers
        hr, hi = (np.ascontiguousarray(h.real, np.float64), np.ascontiguousarray(h.imag, np.float64))
        re, im, tmp = np.empty_like(hr), np.empty_like(hr), np.empty_like(hr)
        out = None
        for s in range(n_src):
            a, b = du[:, s].real, du[:, s].imag
            np.multiply(hi, b, out=re)
            re -= np.multiply(hr, a, out=tmp)
            np.multiply(hr, b, out=im)
            im += np.multiply(hi, a, out=tmp)
            im *= -1.0
            block_re, block_im = np.asarray(reduce(re)), np.asarray(reduce(im))
            if out is None:
                out = np.empty((n_rec, n_src, block_re.shape[1]), np.complex128)
            out[:, s].real = block_re
            out[:, s].imag = block_im
        return out

    def jvp(self, m, dm) -> np.ndarray:
        """``J dm`` ``(B, *data_shape)`` complex, by linearized solves."""
        m = self._check(m)
        dm = np.asarray(dm, float).reshape(m.shape)

        def body(be, sys):
            dmb, ds = be.model(dm[sys.b]), []
            for cols in self._blocks:
                u = sys.solve(be.sources(sys.f, cols))
                ds.append(be.host(be.record(sys.solve(be.linear_source(sys.f, u, dmb)))))
            return np.concatenate(ds, axis=1)

        out = np.empty((m.shape[0],) + self.data_shape, self.complex_dtype)
        tasks = self._tasks(m.shape[0])
        for t, d in zip(tasks, self._run(body, m, tasks)):
            out[t] = d
        return out
