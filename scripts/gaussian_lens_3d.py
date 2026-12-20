"""A 3-D Gaussian lens in a 1 km cube: the wavefield of one source at the centre of the top
face, drawn on three slices through the lens (two vertical, one horizontal below it).

Config: gaussian_lens_3d.json

    HELMSOLVE_GPULIBS=/path/to/gpulibs python scripts/gaussian_lens_3d.py
    python scripts/gaussian_lens_3d.py --solver superlu --n 32
"""

from __future__ import annotations

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness)
from helmsolve.utils.plotting import SOURCE, WAVE_CMAP, apply_style, save

CONFIG_FILE = "gaussian_lens_3d.json"


class GaussianLens3D:
    def __init__(self, args):
        self.args = a = args
        h = a.extent / a.n
        self.grid = PMLGrid((a.n,) * 3, (h,) * 3, pml=a.pml)
        self.v = gaussian_lens((a.n,) * 3, h, background=a.background, contrast=a.contrast,
                               width_x=a.width_x, width_z=a.width_z, width_y=a.width_y)
        self.path = os.path.join(checkpointsdir(a.experiment), "wavefield.npz")

    def train(self):
        a, g = self.args, self.grid
        st = optimal_stencil(*points_per_wavelength(self.v.min(), self.v.max(), g.h[0],
                                                    a.frequency, a.frequency), ndim=3)
        c = (a.n - 1) / 2 * g.h[1]
        source = ([0.0], [c], [c])
        receiver = ([(a.n - 2) * g.h[0]], [c], [c])
        op = Helmholtz(g, [a.frequency], source, receiver, st, f_peak=a.f_peak,
                       solver=a.solver, precision=a.precision, device=f"cuda:{a.gpu_id}")
        t0 = time.perf_counter()
        u = op.wavefields(g.pad(g.flat(slowness(self.v))))[:, 0]
        print(f"{g.size_extended} unknowns, {time.perf_counter() - t0:.1f} s")
        op.close()
        np.savez(self.path, wavefield=g.cut(u))

    def load_checkpoint(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"Checkpoint does not exist: {self.path}")
        self.result = dict(np.load(self.path))

    def visualize(self):
        apply_style()
        a, g = self.args, self.grid
        u = g.unflat(self.result["wavefield"]).real
        lim = np.percentile(np.abs(u), 99)
        km = a.extent / 1e3
        k = a.n // 2
        below = int(round(0.8 * a.n))
        cut = a.background - a.contrast / 2
        coords = (np.arange(a.n) + 0.5) * g.h[0] / 1e3
        slices = ((u[:, :, k], self.v[:, :, k], "x (km)", "z (km)", f"y = {coords[k]:.1f} km"),
                  (u[:, k, :], self.v[:, k, :], "y (km)", "z (km)", f"x = {coords[k]:.1f} km"),
                  (u[below].T, self.v[below].T, "x (km)", "y (km)",
                   f"z = {coords[below]:.1f} km"))
        fig, ax = plt.subplots(1, 3, figsize=(5.6, 2.15), layout="constrained")
        for i, (field, vel, xl, yl, title) in enumerate(slices):
            ax[i].imshow(field, cmap=WAVE_CMAP, vmin=-lim, vmax=lim, extent=[0, km, km, 0])
            if vel.min() < cut:
                ax[i].contour(coords, coords, vel, levels=[cut], colors=SOURCE, linewidths=0.8)
            ax[i].set(xlabel=xl, ylabel=yl, xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
            ax[i].set_title(title, pad=8)       # clear of the source marker on the edge
            if i < 2:
                ax[i].plot(((a.n - 1) / 2 + 0.5) * g.h[0] / 1e3, 0, "*", color=SOURCE, ms=6,
                           clip_on=False)
        save(fig, os.path.join(plotsdir(a.experiment), "wavefield_3d.png"))


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE,
                             ignore_arg_list=["experiment_name", "gpu_id", "phase", "upload"])
    exp = GaussianLens3D(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
