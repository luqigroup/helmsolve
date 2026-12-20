"""Figure style shared by the example scripts: velocity in viridis, wavefields in grey,
solvers in two fixed colours (SuperLU on the CPU, cuDSS on the GPU)."""

from __future__ import annotations

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

VELOCITY_CMAP = "viridis"
WAVE_CMAP = "Greys"
CPU, GPU = "#1f4e9c", "#c0392b"


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })


def colorbar(fig, im, label: str, ax=None, cax=None, ticks=None) -> None:
    """A thin bar beside ``ax`` (or in ``cax``), exactly as tall as the image."""
    if cax is None:
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.05)
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.set_label(label)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.6)


def save(fig, path: str) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved to {path}")
