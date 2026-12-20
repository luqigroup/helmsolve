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

from helmsolve import (Helmholtz2D, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry, velocity)
from helmsolve.utils.plotting import (VELOCITY_CMAP, WAVE_CMAP, apply_style, colorbar,
                                      save)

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
        self.ops = [Helmholtz2D(self.grid, [f], self.sources, self.receivers, st,
                                f_peak=a.f_peak, solver=a.solver) for f in a.frequencies]
        self.m_true = self.grid.flat(slowness(self.v_true))
        self.path = os.path.join(checkpointsdir(a.experiment), "inversion.npz")

    def train(self):
        a, g = self.args, self.grid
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
        sz, sx, rz, rx = sz + hz / 2, sx + hx / 2, rz + hz / 2, rx + hx / 2
        ticks = [0, 0.5, 1, 1.5, 2]
        red = "#c0392b"

        fig, ax = plt.subplots(figsize=(2.6, 2.3), layout="constrained")
        u = g.unflat(r["wavefield"]).real
        lim = np.percentile(np.abs(u), 99)
        im = ax.imshow(u, cmap=WAVE_CMAP, vmin=-lim, vmax=lim, extent=ext)
        ax.contour(x / 1e3, z / 1e3, self.v_true, levels=[a.background - 0.3], colors="C1",
                   linewidths=0.8)
        ax.plot(sx[a.n_sources // 2] / 1e3, sz[a.n_sources // 2] / 1e3, "*", color="C1",
                ms=7, clip_on=False)
        ax.set(xlabel="x (km)", ylabel="z (km)", xticks=ticks, yticks=ticks)
        save(fig, os.path.join(plotsdir(a.experiment), "wavefield.png"))

        fig = plt.figure(figsize=(5.6, 1.85))
        ax = ImageGrid(fig, (0.08, 0.19, 0.56, 0.72), nrows_ncols=(1, 2), axes_pad=0.1,
                       cbar_mode="single", cbar_location="right", cbar_pad=0.05,
                       cbar_size="4%")
        vmin, vmax = self.v_true.min(), self.v_true.max()
        for k, (field, title) in enumerate(((self.v_true, "True"),
                                            (velocity(g.unflat(r["m"])), "Recovered"))):
            im = ax[k].imshow(field, cmap=VELOCITY_CMAP, vmin=vmin, vmax=vmax, extent=ext)
            ax[k].set_title(title, pad=3)
            ax[k].set_xlabel("x (km)")
            ax[k].set(xticks=ticks if k else ticks[:-1], yticks=ticks)
        ax[0].plot(sx[::2] / 1e3, sz[::2] / 1e3 + 0.02, "v", color=red, ms=2.5, clip_on=False)
        ax[0].plot(rx[::5] / 1e3, rz[::5] / 1e3 - 0.01, "^", color=red, ms=2.5, clip_on=False)
        ax[0].set_ylabel("z (km)")
        colorbar(fig, im, "velocity (km/s)", cax=ax.cbar_axes[0],
                 ticks=[1.4, 1.6, 1.8, 2.0])
        axm = fig.add_axes((0.775, 0.19, 0.215, 0.72))
        mid = a.nx // 2
        axm.plot(self.v_true[:, mid], z / 1e3, color="k", label="true")
        axm.plot(velocity(g.unflat(r["m"]))[:, mid], z / 1e3, color=red, label="recovered")
        axm.axvline(a.background, color="k", ls="--", lw=0.8, label="start")
        axm.set(xlabel="velocity (km/s)", ylim=(a.nz * hz / 1e3, 0), xlim=(None, 2.06),
                yticks=ticks)
        axm.set_title(f"x = {x[mid] / 1e3:.1f} km", pad=3)
        axm.legend(frameon=False, loc="center", bbox_to_anchor=(0.6, 0.5), handlelength=1.5)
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
