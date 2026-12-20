"""Run time of one misfit and its gradient (forward and adjoint solves of every source at
one frequency) for the Gaussian lens on finer and finer grids of the same 2 km square:
SuperLU on one CPU core, cuDSS on the GPU, and, when ``julia_times`` names the output of
``scripts/julia_timing.jl``, the factorization and solves of the Julia code
SVGDADMMSampler.jl (UMFPACK, one core). Then the models per second of the CPU path
over a batch of models against the number of threads.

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
from matplotlib.ticker import NullFormatter
from threadpoolctl import threadpool_limits
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from helmsolve import (Helmholtz2D, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry)
from helmsolve.utils.plotting import CPU, GPU, apply_style, save

CONFIG_FILE = "benchmark.json"
EXTENT = 2000.0


def lens_problem(n: int, frequency: float, n_sources: int, solver: str, workers: int = 1):
    """The operator and the lens model on an ``n x n`` grid of the 2 km square."""
    h = EXTENT / n
    grid = PMLGrid((n, n), (h, h), pml=20)
    v = gaussian_lens((n, n), h)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), h, frequency, frequency))
    op = Helmholtz2D(grid, [frequency], *transmission_geometry(grid, n_sources), st,
                     solver=solver, workers=workers)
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

    def _train(self):
        a = self.args
        out = dict(sizes=[], threads=[])
        for n in a.sizes:
            row = dict(n=n)
            for solver in ("superlu", "cudss"):
                op, m = lens_problem(n, a.frequency, a.n_sources, solver)
                obs = np.zeros(op.data_shape, complex)
                row["unknowns"] = op.n_model
                row[solver] = seconds(lambda: op.misfit(m, obs, 1.0), a.repeat)
                op.close()
            out["sizes"].append(row)
            print(row, flush=True)
        batch = max(a.threads)
        for w in a.threads:
            op, m = lens_problem(a.thread_size, a.frequency, a.n_sources, "superlu", w)
            ms = np.repeat(m[None], batch, 0)
            obs = np.zeros(op.data_shape, complex)
            t = seconds(lambda: op.misfit(ms, obs, 1.0), 1)
            out["threads"].append(dict(threads=w, models_per_second=batch / t))
            print(out["threads"][-1], flush=True)
        op, m = lens_problem(a.thread_size, a.frequency, a.n_sources, "cudss")
        obs = np.zeros(op.data_shape, complex)
        out["gpu_models_per_second"] = 1.0 / seconds(lambda: op.misfit(m, obs, 1.0), a.repeat)
        json.dump(out, open(self.path, "w"), indent=1)

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = json.load(open(self.path))
        self.julia = None
        path = self.args.julia_times
        if path and not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                path)
        if path and os.path.isfile(path):
            self.julia = json.load(open(path))

    def visualize(self):
        apply_style()
        r = self.result
        fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.0), layout="constrained")
        n = np.array([x["unknowns"] for x in r["sizes"]], float)
        ax[0].loglog(n, [x["superlu"] for x in r["sizes"]], "o-", color=CPU, ms=3,
                     label="SuperLU, one core")
        ax[0].loglog(n, [x["cudss"] for x in r["sizes"]], "s-", color=GPU, ms=3,
                     label="cuDSS, GPU")
        if self.julia is not None:
            ax[0].loglog([x["unknowns"] for x in self.julia],
                         [x["seconds"] for x in self.julia], "^--", color="k", ms=3,
                         label="Julia code, one core")
        ax[0].set(xlabel="unknowns", ylabel="seconds per gradient")
        ax[0].set_xticks([2e4, 5e4, 1e5, 2e5, 5e5], ["2e4", "5e4", "1e5", "2e5", "5e5"])
        ax[0].xaxis.set_minor_formatter(NullFormatter())
        ax[0].set_ylim(0.012, None)
        ax[0].legend(frameon=False, loc="lower right", handlelength=1.8)
        th = [x["threads"] for x in r["threads"]]
        ax[1].plot(th, [1 / x["models_per_second"] for x in r["threads"]], "o-", color=CPU,
                   ms=3, label="SuperLU, threads")
        ax[1].axhline(1 / r["gpu_models_per_second"], color=GPU, ls="--", label="cuDSS, GPU")
        ax[1].set(xlabel="CPU threads", ylabel="seconds per gradient", xticks=th,
                  ylim=(0, None))
        ax[1].legend(frameon=False, loc="upper right")
        save(fig, os.path.join(plotsdir(self.args.experiment), "benchmark.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload",
                                      "julia_times"],
        sequence_args_and_types=[("sizes", int), ("threads", int)])
    exp = Benchmark(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
