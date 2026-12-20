"""The Gaussian lens of SVGDADMMSampler.jl's example (2 km by 2 km at 10 m, 50 sources at
the top, a receiver at every node near the bottom, one frequency): the data with complex
Gaussian noise of standard deviation ``noise_rel`` times the largest datum, a wavefield, and
an inversion by L-BFGS-B from the constant background within that example's bounds. The
example uses one frequency, 4 Hz; the inversion here goes from low to high frequency, ``iterations``
steps at each of ``frequencies``, each starting where the previous one stopped.

Config: gaussian_lens.json

    python scripts/gaussian_lens.py
    HELMSOLVE_GPULIBS=/path/to/gpulibs python scripts/gaussian_lens.py --solver cudss
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud
from mpl_toolkits.axes_grid1 import ImageGrid
from scipy.optimize import minimize

from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry, velocity)
from helmsolve.utils.plotting import (RECEIVER, RECOVERED, SOURCE, VELOCITY_CMAP, WAVE_CMAP,
                                      apply_style, colorbar, save)

CONFIG_FILE = "gaussian_lens.json"


class GaussianLens:
    def __init__(self, args):
        self.args = a = args
        self.grid = PMLGrid((a.nz, a.nx), (a.spacing, a.spacing), pml=a.pml)
        self.v_true = gaussian_lens((a.nz, a.nx), a.spacing, background=a.background)
        st = optimal_stencil(*points_per_wavelength(self.v_true.min(), self.v_true.max(),
                                                    a.spacing, min(a.frequencies),
                                                    max(a.frequencies)))
        self.sources, self.receivers = transmission_geometry(self.grid, a.n_sources,
                                                             a.receiver_stride)
        self.stencil = st
        self.m_true = self.grid.flat(slowness(self.v_true))
        self.path = os.path.join(checkpointsdir(a.experiment), "inversion.npz")

    def train(self):
        a, g = self.args, self.grid
        self.ops = [Helmholtz(g, [f], self.sources, self.receivers, self.stencil,
                              f_peak=a.f_peak, solver=a.solver, precision=a.precision,
                              device=f"cuda:{max(a.gpu_id, 0)}") for f in a.frequencies]
        rng = np.random.default_rng(a.seed)
        bounds = [(0.95 * self.m_true.min(), 1.2 * self.m_true.max())] * g.size
        m = np.full(g.size, 1.0 / a.background ** 2)
        for op in self.ops:
            clean = op.data(g.pad(self.m_true))[0]
            sd = a.noise_rel * np.abs(clean).max() / np.sqrt(2)
            observed = clean + sd * (rng.standard_normal(clean.shape)
                                     + 1j * rng.standard_normal(clean.shape))
            scale = op.misfit(g.pad(m), observed, sd, grad=False)[0][0]

            def fun(x):
                value, grad, _ = op.misfit(g.pad(x), observed, sd)
                return value[0] / scale, g.pad_adjoint(grad[0]) / scale

            res = minimize(fun, m, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(maxiter=a.iterations, maxfun=2 * a.iterations,
                                        ftol=0.0, gtol=0.0))
            m = res.x
            print(f"{op.freqs[0]:g} Hz: misfit {scale:.4g} -> {res.fun * scale:.4g} "
                  f"(noise level {observed.size}), {res.nit} iterations")
        k = int(np.argmin(np.abs(np.asarray(a.frequencies) - 4.0)))
        field = self.ops[k].wavefields(g.pad(self.m_true))[:, a.n_sources // 2]
        for op in self.ops:
            op.close()
        np.savez(self.path, m=m, wavefield=g.cut(field))

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = dict(np.load(self.path))

    def visualize(self):
        apply_style()
        a, g, r = self.args, self.grid, self.result
        hz, hx = g.h
        z, x = (c + h / 2 for c, h in zip(g.axes(), g.h))     # cell centres, metres
        ext = [0, a.nx * hx / 1e3, a.nz * hz / 1e3, 0]
        (sz, sx), (rz, rx) = self.sources, self.receivers
        ticks = [0, 1, 2]
        mid = a.n_sources // 2

        fig, ax = plt.subplots(figsize=(2.4, 2.45), layout="constrained")
        u = g.unflat(r["wavefield"]).real
        lim = np.percentile(np.abs(u), 99)
        ax.imshow(u, cmap=WAVE_CMAP, vmin=-lim, vmax=lim, extent=ext)
        ax.contour(x / 1e3, z / 1e3, self.v_true, levels=[a.background - 0.3], colors=SOURCE,
                   linewidths=0.8)
        ax.plot([], [], color=SOURCE, lw=0.8, label="lens")
        ax.plot((sx[mid] + hx / 2) / 1e3, (sz[mid] + hz / 2) / 1e3, "*", color=SOURCE, ms=7,
                clip_on=False, label="source")
        ax.plot((rx[::8] + hx / 2) / 1e3, (rz[::8] + hz / 2) / 1e3, "^", color=RECEIVER,
                ms=2.2, clip_on=False, label="receivers")
        ax.set(xlabel="x (km)", ylabel="z (km)", xticks=ticks, yticks=ticks)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.2,
                  columnspacing=1.0, handletextpad=0.4)
        save(fig, os.path.join(plotsdir(a.experiment), "wavefield.png"))

        recovered = velocity(g.unflat(r["m"]))
        fig = plt.figure(figsize=(5.0, 1.9))
        grid = ImageGrid(fig, (0.07, 0.2, 0.6, 0.7), nrows_ncols=(1, 2), axes_pad=0.08,
                         cbar_mode="single", cbar_location="right", cbar_pad=0.05,
                         cbar_size="5%")
        vmin, vmax = self.v_true.min(), a.background
        for k, (field, title) in enumerate(((self.v_true, "true"), (recovered, "recovered"))):
            im = grid[k].imshow(field, cmap=VELOCITY_CMAP, vmin=vmin, vmax=vmax, extent=ext)
            grid[k].set_title(title)
            grid[k].set(xlabel="x (km)", xticks=ticks if k else ticks[:-1], yticks=ticks)
            grid[k].axvline(x[a.nx // 2] / 1e3, color="w", lw=0.6, ls=":")
        grid[0].set_ylabel("z (km)")
        colorbar(fig, im, "velocity (km/s)", cax=grid.cbar_axes[0], ticks=[1.4, 1.6, 1.8, 2.0],
                 extend="max" if recovered.max() > vmax else "neither")
        pos = grid[0].get_position()
        axp = fig.add_axes((0.8, pos.y0, 0.17, pos.height))
        axp.plot(self.v_true[:, a.nx // 2], z / 1e3, color="k", label="true")
        axp.plot(recovered[:, a.nx // 2], z / 1e3, color=RECOVERED, label="recovered")
        axp.set(xlabel="velocity (km/s)", ylim=(a.nz * hz / 1e3, 0), yticks=ticks,
                xticks=[1.4, 1.7, 2.0], xlim=(1.35, 2.05))
        axp.set_title(f"x = {x[a.nx // 2] / 1e3:.0f} km")
        for k, (label, color) in enumerate((("true", "k"), ("recovered", RECOVERED))):
            axp.text(0.04, 0.98 - 0.09 * k, label, color=color, transform=axp.transAxes,
                     va="top", fontsize=7)        # named in place: a legend's handles overlap
        save(fig, os.path.join(plotsdir(a.experiment), "inversion.png"))


if __name__ == "__main__":
    args = setup_environment(
        CONFIG_FILE, ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"],
        sequence_args_and_types=[("frequencies", float)])
    exp = GaussianLens(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
