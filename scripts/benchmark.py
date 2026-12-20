"""Run time of one misfit and its gradient (forward and adjoint solves of every source at
one frequency) for the Gaussian lens on finer and finer grids, in single precision with one
refinement step (the operator's default): a 2 km square in 2-D (50 sources at the top, a
receiver at every node near the bottom) and a 1 km cube in 3-D (a grid of sources at the
top, receivers on every other node of a plane near the bottom), with SuperLU on one core,
PARDISO on every core and cuDSS on the GPU. Then the time per gradient over a batch of 2-D
models against the number of CPU threads, and in 3-D on the GPU the time in double and
single precision and with the factors in host memory, up to the size where each runs out of
memory.

Config: benchmark.json

    HELMSOLVE_GPULIBS=/path/to/gpulibs HELMSOLVE_CPULIBS=/path/to/site-packages \\
        python scripts/benchmark.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud
from threadpoolctl import threadpool_limits

from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry)
from helmsolve.utils.plotting import CPU, GPU, PARDISO, apply_style, save

CONFIG_FILE = "benchmark.json"
SOLVERS = ("superlu", "pardiso", "cudss")


def lens_problem(n: int, ndim: int, a, **kwargs):
    """The operator and the lens model on an ``n^ndim`` grid."""
    extent = a.extent_2d if ndim == 2 else a.extent_3d
    h = extent / n
    shape = (n,) * ndim
    grid = PMLGrid(shape, (h,) * ndim, pml=a.pml_2d if ndim == 2 else a.pml_3d)
    v = gaussian_lens(shape, h, width_x=0.125 * extent / 1000.0, width_z=0.25 * extent / 1000.0)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), h, a.frequency, a.frequency),
                         ndim=ndim)
    geometry = (transmission_geometry(grid, a.n_sources_2d) if ndim == 2
                else transmission_geometry(grid, a.n_sources_3d, receiver_stride=2))
    op = Helmholtz(grid, [a.frequency], *geometry, st, **kwargs)
    return op, grid.pad(grid.flat(slowness(v)))


def _measure(args: dict, n: int, ndim: int, batch: int, repeat, kwargs: dict):
    """:meth:`Benchmark._measure` in a child process."""
    return Benchmark(SimpleNamespace(**args))._measure(n, ndim, batch, repeat, **kwargs)


def _power_of_ten(v: float, _) -> str:
    """``3e5`` as ``3 x 10^5`` (``10^5`` for ``1e5``), for tick labels."""
    e = int(np.floor(np.log10(v) + 1e-9))
    m = v / 10 ** e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\times10^{{{e}}}$"


def seconds(fn, repeat: int) -> float:
    """Median wall time of ``fn`` after one warm-up call (the misfit returns host arrays, so
    the GPU's work is done when it returns)."""
    fn()
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.path = os.path.join(checkpointsdir(args.experiment), "benchmark.json")

    def _time(self, n, ndim, batch=1, repeat=None, **kwargs):
        """``(unknowns, seconds per gradient)``, or ``(unknowns, None)`` when the GPU runs
        out of memory. Every GPU case runs in a process of its own, so that each starts from
        an empty device (cuDSS keeps the memory it freed for the process's next system)."""
        if kwargs.get("solver") != "cudss":
            return self._measure(n, ndim, batch, repeat, **kwargs)
        with mp.get_context("spawn").Pool(1) as pool:
            return pool.apply(_measure, (vars(self.args), n, ndim, batch, repeat, kwargs))

    def _measure(self, n, ndim, batch=1, repeat=None, **kwargs):
        """:meth:`_time` in this process."""
        if kwargs.get("solver") == "cudss":
            kwargs["device"] = f"cuda:{self.args.gpu_id}"
        if kwargs.get("solver") == "pardiso":
            kwargs.setdefault("threads", self.args.pardiso_threads)
        op, m = lens_problem(n, ndim, self.args, **kwargs)
        ms = np.repeat(m[None], batch, 0)
        obs = np.zeros(op.data_shape, complex)
        try:
            t = seconds(lambda: op.misfit(ms, obs, 1.0), repeat or self.args.repeat) / batch
        except Exception as err:
            from helmsolve.solvers.cudss import out_of_memory
            if kwargs.get("solver") != "cudss" or not out_of_memory(err):
                raise
            t = None
        op.close()
        return op.n_model, t

    def train(self):
        a = self.args
        out = {"2d": [], "3d": [], "threads": [], "memory": []}

        def dump():
            json.dump(out, open(self.path, "w"), indent=1)
        for ndim, sizes, superlu_max in ((2, a.sizes_2d, a.superlu_max_2d),
                                         (3, a.sizes_3d, a.superlu_max_3d)):
            for n in sizes:
                row = dict(n=n)
                for name in SOLVERS:
                    if name == "superlu" and n > superlu_max:
                        continue
                    row["unknowns"], row[name] = self._time(n, ndim, solver=name)
                out[f"{ndim}d"].append(row)
                print(ndim, row, flush=True)
                dump()
        batch = max(a.threads)
        for w in a.threads:
            row = dict(threads=w)
            with threadpool_limits(1):
                for name in SOLVERS[:2]:
                    extra = dict(threads=1) if name == "pardiso" else {}
                    row[name] = self._time(a.thread_size, 2, batch, 1, solver=name, workers=w,
                                           **extra)[1]
            out["threads"].append(row)
            print(row, flush=True)
        out["gpu_thread_size"] = self._time(a.thread_size, 2, solver="cudss")[1]
        dump()
        for n in a.sizes_memory_3d:
            row = dict(n=n)
            for name, kw in (("double", dict(precision="double")), ("single", {}),
                             ("hybrid", dict(gpu_memory="hybrid"))):
                row["unknowns"], row[name] = self._time(n, 3, repeat=1, solver="cudss", **kw)
            out["memory"].append(row)
            print("memory", row, flush=True)
            dump()

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = json.load(open(self.path))

    def visualize(self):
        apply_style()
        r = self.result
        fig, ax = plt.subplots(2, 2, figsize=(6.0, 3.9), layout="constrained")
        solvers = (("superlu", CPU, "o", "SuperLU, one core"),
                   ("pardiso", PARDISO, "^", f"PARDISO, {self.args.pardiso_threads} cores"),
                   ("cudss", GPU, "s", "cuDSS, GPU"))
        for k, (key, title) in enumerate((("2d", "2-D"), ("3d", "3-D"))):
            axk = ax[0, k]
            for name, color, marker, label in solvers:
                rows = [x for x in r[key] if x.get(name) is not None]
                axk.loglog([x["unknowns"] for x in rows], [x[name] for x in rows],
                           marker + "-", color=color, ms=3, label=label)
            axk.set(title=title, xlabel="unknowns")
        ax[0, 0].set_xticks([3e4, 1e5, 3e5, 1e6])
        ax[0, 1].set_xticks([3e4, 1e5, 3e5])
        ax[0, 0].set_ylabel("seconds per gradient")
        ax[0, 0].legend(loc="upper left")
        th = [x["threads"] for x in r["threads"]]
        axc = ax[1, 0]
        for name, color, marker, label in solvers[:2]:
            axc.plot(th, [x[name] for x in r["threads"]], marker + "-", color=color, ms=3,
                     label=label.split(",")[0])
        axc.axhline(r["gpu_thread_size"], color=GPU, ls="--", label="cuDSS, GPU")
        n = self.args.thread_size + 2 * self.args.pml_2d
        axc.set(xlabel="CPU cores, one model on each", ylabel="seconds per gradient",
                xticks=th, ylim=(0, None), title=f"2-D, {n} x {n}, {max(th)} models")
        axc.legend(loc="upper right")
        axd = ax[1, 1]
        mem = r["memory"]
        fits = [x for x in mem if x.get("single") is not None]
        # host memory from the last size whose factors fit on the device: below it the two
        # coincide
        host = fits[-1:] + [x for x in mem if x.get("single") is None]
        for rows, name, marker, ls, label in (
                (mem, "double", "s", "--", "double"),
                (fits, "single", "s", "-", "single"),
                (host, "hybrid", "D", ":", "single, host memory")):
            rows = [x for x in rows if x.get(name) is not None]
            axd.loglog([x["unknowns"] for x in rows], [x[name] for x in rows], marker + ls,
                       color=GPU, ms=3, label=label, mfc="none" if name == "double" else GPU)
        axd.set(xlabel="unknowns", title="3-D on the GPU, up to its memory")
        axd.set_xticks([2e5, 4e5, 8e5])
        axd.set_yticks([1, 3, 10, 30])
        axd.legend(loc="lower right")
        # one notation: unknowns as powers of ten, seconds as plain numbers
        for a_ in (ax[0, 0], ax[0, 1], axd):
            a_.xaxis.set_major_formatter(FuncFormatter(_power_of_ten))
            a_.xaxis.set_minor_locator(NullLocator())
            a_.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        save(fig, os.path.join(plotsdir(self.args.experiment), "benchmark.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("sizes_2d", int), ("sizes_3d", int), ("threads", int),
                                 ("sizes_memory_3d", int)])
    exp = Benchmark(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
