"""Run time of one misfit and its gradient (forward and adjoint solves of every source at
one frequency) for the Gaussian lens on finer and finer grids: a 2 km square in 2-D (50
sources at the top, a receiver at every node near the bottom) and a 1 km cube in 3-D (a grid
of sources at the top, receivers on every other node of a plane near the bottom), on one CPU
core (SuperLU) and on the GPU (cuDSS). Then the time per gradient over a batch of 2-D models
against the number of CPU threads.

Config: benchmark.json

    HELMSOLVE_GPULIBS=/path/to/gpulibs python scripts/benchmark.py
"""

from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud
from threadpoolctl import threadpool_limits

from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry)
from helmsolve.utils.plotting import CPU, GPU, apply_style, save

CONFIG_FILE = "benchmark.json"


def lens_problem(n: int, ndim: int, a, solver: str, workers: int = 1):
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
    op = Helmholtz(grid, [a.frequency], *geometry, st, solver=solver, workers=workers)
    return op, grid.pad(grid.flat(slowness(v)))


def seconds(fn, repeat: int) -> float:
    """Median wall time of ``fn`` after one warm-up call."""
    fn()
    out = []
    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.path = os.path.join(checkpointsdir(args.experiment), "benchmark.json")

    def train(self):
        with threadpool_limits(1):          # one BLAS thread per solve, threads by workers
            self._train()

    def _time(self, n, ndim, solver, workers=1, batch=1, repeat=None):
        op, m = lens_problem(n, ndim, self.args, solver, workers)
        ms = np.repeat(m[None], batch, 0)
        obs = np.zeros(op.data_shape, complex)
        t = seconds(lambda: op.misfit(ms, obs, 1.0), repeat or self.args.repeat)
        op.close()
        return op.n_model, t / batch

    def _train(self):
        a = self.args
        out = {"2d": [], "3d": [], "threads": []}
        for ndim, sizes, cpu_max in ((2, a.sizes_2d, max(a.sizes_2d)),
                                     (3, a.sizes_3d, a.cpu_max_3d)):
            for n in sizes:
                row = dict(n=n)
                for solver in ("superlu", "cudss"):
                    if solver == "superlu" and n > cpu_max:
                        continue
                    row["unknowns"], row[solver] = self._time(n, ndim, solver)
                out[f"{ndim}d"].append(row)
                print(ndim, row, flush=True)
                json.dump(out, open(self.path, "w"), indent=1)
        batch = max(a.threads)
        for w in a.threads:
            _, t = self._time(a.thread_size, 2, "superlu", w, batch, repeat=1)
            out["threads"].append(dict(threads=w, seconds=t))
            print(out["threads"][-1], flush=True)
        out["gpu_thread_size"] = self._time(a.thread_size, 2, "cudss")[1]
        json.dump(out, open(self.path, "w"), indent=1)

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = json.load(open(self.path))

    def visualize(self):
        apply_style()
        r = self.result
        fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.9), layout="constrained")
        for k, (key, title) in enumerate((("2d", "2-D"), ("3d", "3-D"))):
            for solver, color, marker, label in (("superlu", CPU, "o", "CPU, one core"),
                                                 ("cudss", GPU, "s", "GPU")):
                rows = [x for x in r[key] if solver in x]
                ax[k].loglog([x["unknowns"] for x in rows], [x[solver] for x in rows],
                             marker + "-", color=color, ms=3, label=label)
            ax[k].set_title(title)
            ax[k].set_xlabel("unknowns")
        ax[0].set_ylabel("seconds per gradient")
        ax[0].legend(frameon=False, loc="upper left", handlelength=1.6)
        th = [x["threads"] for x in r["threads"]]
        ax[2].plot(th, [x["seconds"] for x in r["threads"]], "o-", color=CPU, ms=3,
                   label="CPU")
        ax[2].axhline(r["gpu_thread_size"], color=GPU, ls="--", label="GPU")
        n = self.args.thread_size + 2 * self.args.pml_2d
        ax[2].set(xlabel="CPU threads", xticks=th, ylim=(0, None),
                  title=f"2-D, {n} x {n}, batch of {max(th)}")
        ax[2].legend(frameon=False, loc="upper right", handlelength=1.6)
        save(fig, os.path.join(plotsdir(self.args.experiment), "benchmark.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("sizes_2d", int), ("sizes_3d", int), ("threads", int)])
    exp = Benchmark(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
