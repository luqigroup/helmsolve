"""The frequency-domain acoustic forward map, its adjoint and its linearization.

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

with one factorization of ``A`` and one of ``A^H`` per model and frequency.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from helmsolve.acquisition import placement, ricker_spectrum
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.grid import PMLGrid
from helmsolve.layer import apply
from helmsolve.solvers import superlu
from helmsolve.stencil import Stencil

SOLVERS = ("superlu", "cudss")
_SHARED = ("indptr", "indices", "rows", "transpose", "mass_values")


def _share_pattern(mats: list[HelmholtzMatrix]) -> None:
    """Point every frequency's pattern arrays and mass at the first one's (they are equal:
    only ``DEL`` and the stretching depend on the frequency)."""
    first = mats[0]
    for mt in mats[1:]:
        for name in _SHARED:
            if not np.array_equal(getattr(mt, name), getattr(first, name)):
                raise RuntimeError(f"the frequencies' matrices differ in {name}")
            setattr(mt, name, getattr(first, name))


class Helmholtz:
    """The map ``m`` (``(B, Ne)`` or ``(Ne,)``, float64, extended grid) to data ``(B,
    n_freq, n_rec, n_src)`` complex. Calling it is a torch layer returning the data as
    ``(..., 2)`` (real and imaginary parts), whose backward pass is the adjoint; when ``m``
    requires a gradient the forward pass keeps the wavefields (``Ne x n_src`` complex per
    model and frequency) so that the backward pass only factors ``A^H``; with
    ``keep_fields=False`` it keeps none and the backward pass solves forward again.

    Args:
        grid: The :class:`PMLGrid`.
        frequencies: Frequencies (Hz).
        sources, receivers: ``(z, x)`` arrays in metres (physical grid).
        stencil: The 9-point weights (:func:`helmsolve.stencil.optimal_stencil`).
        f_peak: Peak frequency of the Ricker spectrum that scales the sources.
        solver: ``"superlu"`` (CPU) or ``"cudss"`` (GPU; :mod:`helmsolve.gpu`).
        workers: Threads over (model, frequency) pairs on the CPU.
        device: The GPU of ``solver="cudss"``.
        keep_fields: Whether the torch layer keeps the forward wavefields for its backward
            pass (memory for time).
    """

    def __init__(self, grid: PMLGrid, frequencies, sources, receivers, stencil: Stencil,
                 f_peak: float = 6.0, solver: str = "superlu", workers: int = 1,
                 device: str = "cuda", keep_fields: bool = True) -> None:
        if solver not in SOLVERS:
            raise ValueError(f"solver in {SOLVERS}; got {solver!r}")
        if int(workers) < 1:
            raise ValueError(f"workers must be at least 1; got {workers!r}")
        self.freqs = np.atleast_1d(np.asarray(frequencies, float))
        if self.freqs.ndim != 1 or np.any(self.freqs <= 0):
            raise ValueError(f"frequencies must be positive; got {frequencies!r}")
        self.grid, self.stencil, self.solver, self.device = grid, stencil, solver, device
        self.mats = [HelmholtzMatrix(grid, stencil, f) for f in self.freqs]
        _share_pattern(self.mats)
        inject = placement(grid, *sources)
        self.S = inject.toarray().astype(complex)
        self.weights = np.array([ricker_spectrum(f, f_peak) for f in self.freqs])
        self.R = placement(grid, *receivers).T.tocsr()
        self.data_shape = (self.freqs.size, self.R.shape[0], inject.shape[1])
        self.workers = int(workers)
        self.keep_fields = bool(keep_fields)
        self._gpu = None
        if solver == "cudss":
            from helmsolve.gpu import GpuMisfit
            self._gpu = GpuMisfit(self, device)

    def __call__(self, m: torch.Tensor) -> torch.Tensor:
        return apply(self, m)

    def close(self) -> None:
        """Release the GPU solver's memory (the operator stays usable)."""
        if self._gpu is not None:
            self._gpu.system.free()

    def __enter__(self) -> Helmholtz:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def n_model(self) -> int:
        return self.grid.size_extended

    def _check(self, m) -> np.ndarray:
        m = np.atleast_2d(np.asarray(m, float))
        if m.ndim != 2 or m.shape[1] != self.n_model or not np.isfinite(m).all():
            raise ValueError(f"m must be finite with shape (B, {self.n_model}); got {m.shape}")
        return m

    def _map(self, fn, tasks):
        """``fn`` over ``tasks`` on the worker threads, results in order."""
        if self.workers <= 1 or len(tasks) <= 1:
            return [fn(t) for t in tasks]
        with ThreadPoolExecutor(min(self.workers, len(tasks))) as ex:
            return list(ex.map(fn, tasks))

    def _tasks(self, B: int):
        return [(b, f) for b in range(B) for f in range(self.freqs.size)]

    def _forward(self, mb: np.ndarray, f: int):
        """Matrix values, factors, wavefields ``(Ne, n_src)`` and data ``(n_rec, n_src)``
        at one model."""
        values = self.mats[f].values(mb)
        lu = superlu.factorize(self.mats[f], values)
        u = lu.solve(self.S)
        u *= self.weights[f]
        return values, lu, u, self.R @ u

    def _adjoint_solve(self, f: int, values: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """``A^-H rhs`` from a factorization of ``A^H`` (:mod:`helmsolve.solvers.superlu`)."""
        return superlu.factorize(self.mats[f], values, adjoint=True).solve(rhs)

    def _contract(self, f: int, lam: np.ndarray, u: np.ndarray) -> np.ndarray:
        """``-Re omega^2 c sum_s conj(lam) (B u)`` ``(Ne,)``."""
        mt = self.mats[f]
        return -np.real(mt.omega2 * mt.c * np.einsum("ij,ij->i", lam.conj(), mt.mass_times(u)))

    def wavefields(self, m, frequency: int = 0) -> np.ndarray:
        """Wavefields of every source at one model ``(Ne,)`` and frequency index, ``(Ne,
        n_src)`` complex (a numpy array whatever the solver)."""
        m = self._check(m)
        if m.shape[0] != 1:
            raise ValueError(f"one model at a time; got {m.shape[0]}")
        if self._gpu is not None:
            return self._gpu.wavefields(m[0], frequency).cpu().numpy()
        return self._forward(m[0], frequency)[2]

    def data(self, m, fields: bool = False):
        """Complex data ``(B, n_freq, n_rec, n_src)``; with ``fields``, also the wavefields
        as a dict ``{(b, f): U}`` (numpy on the CPU, torch on the GPU), for :meth:`vjp`."""
        m = self._check(m)
        if self._gpu is not None:
            return self._gpu.data(m, fields)
        out = np.empty((m.shape[0],) + self.data_shape, complex)
        kept = {}

        def fn(t):
            _, _, u, d = self._forward(m[t[0]], t[1])
            return (u if fields else None), d

        tasks = self._tasks(m.shape[0])
        for t, (u, d) in zip(tasks, self._map(fn, tasks)):
            out[t] = d
            if fields:
                kept[t] = u
        return (out, kept) if fields else out

    def misfit(self, m, observed, sd, grad: bool = True):
        """``0.5 sum |(D(m) - observed) / sd|^2`` over the real and imaginary parts of
        every datum, per row of ``m`` ``(B, Ne)``, with its gradient and the data, fused:
        per sample and frequency the factorization of ``A`` and the forward solves, then
        that of ``A^H`` and the adjoint solves, and the contraction. ``observed`` has the
        data's shape (complex), ``sd`` broadcasts to it. Returns ``(values (B,), grads (B,
        Ne) or None, data (B, *data_shape))``."""
        m = self._check(m)
        obs = np.broadcast_to(np.asarray(observed, complex), self.data_shape)
        sd = np.broadcast_to(np.asarray(sd, float), self.data_shape)
        if self._gpu is not None:
            return self._gpu.misfit(m, obs, sd, grad)

        def fn(t):
            b, f = t
            values, lu, u, d = self._forward(m[b], f)
            del lu
            res = (d - obs[f]) / sd[f]
            value = 0.5 * float(np.sum(res.real ** 2 + res.imag ** 2))
            g = None
            if grad:
                lam = self._adjoint_solve(f, values, self.R.T @ (res / sd[f]))
                g = self._contract(f, lam, u)
            return value, g, d

        B, tasks = m.shape[0], self._tasks(m.shape[0])
        values, data = np.zeros(B), np.empty((B,) + self.data_shape, complex)
        grads = np.zeros(m.shape) if grad else None
        for (b, f), (v, g, d) in zip(tasks, self._map(fn, tasks)):
            values[b] += v
            data[b, f] = d
            if grad:
                grads[b] += g
        return values, grads, data

    def vjp(self, m, V, fields: dict | None = None) -> np.ndarray:
        """``J^T V`` ``(B, Ne)`` for the complex cotangent ``V`` ``(B, *data_shape)``
        (module docstring); ``fields`` from :meth:`data` saves the forward solves."""
        m = self._check(m)
        V = np.asarray(V, complex).reshape((m.shape[0],) + self.data_shape)
        if self._gpu is not None:
            return self._gpu.vjp(m, V, fields)

        def fn(t):
            b, f = t
            if fields is None:
                values, lu, u, _ = self._forward(m[b], f)
                del lu
            else:
                values, u = self.mats[f].values(m[b]), fields[t]
            return self._contract(f, self._adjoint_solve(f, values, self.R.T @ V[b, f]), u)

        out = np.zeros(m.shape)
        tasks = self._tasks(m.shape[0])
        for (b, _), g in zip(tasks, self._map(fn, tasks)):
            out[b] += g
        return out

    def jvp(self, m, dm) -> np.ndarray:
        """``J dm`` ``(B, *data_shape)`` complex, by linearized solves (on the CPU whatever
        the solver)."""
        m = self._check(m)
        dm = np.asarray(dm, float).reshape(m.shape)

        def fn(t):
            b, f = t
            _, lu, u, _ = self._forward(m[b], f)
            src = self.mats[f].model_derivative(u) * dm[b][:, None]
            return -(self.R @ lu.solve(src))

        out = np.empty((m.shape[0],) + self.data_shape, complex)
        tasks = self._tasks(m.shape[0])
        for (b, f), d in zip(tasks, self._map(fn, tasks)):
            out[b, f] = d
        return out
