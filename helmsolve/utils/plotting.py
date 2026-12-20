"""Figure style shared by the example scripts, drawn at printed size (labels 8 pt, ticks
and legends 7 pt): velocity in viridis, wavefields in grey, solvers in three fixed colours
(SuperLU blue, PARDISO green, the GPU red), sources and the lens outline in orange, receivers in black. Each
figure is saved as a PNG and a vector PDF with no metadata."""

from __future__ import annotations

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

VELOCITY_CMAP = "viridis"
WAVE_CMAP = "Greys"
CPU, GPU, PARDISO = "#1f4e9c", "#c0392b", "#2a9d8f"
SOURCE, RECEIVER = "#e67e22", "k"
RECOVERED = GPU


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "axes.titlepad": 3, "legend.handlelength": 1.6, "legend.frameon": False,
        "image.interpolation": "nearest",
    })


def colorbar(fig, im, label: str, ax=None, cax=None, ticks=None, extend="neither") -> None:
    """A thin bar beside ``ax`` (or in ``cax``), exactly as tall as the image; ``extend``
    marks values beyond the color range."""
    if cax is None:
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.05)
    cb = fig.colorbar(im, cax=cax, ticks=ticks, extend=extend)
    cb.set_label(label)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.6)


def save(fig, path: str) -> None:
    """``path`` (PNG, 300 dpi) and the same name as a PDF."""
    meta = {"Creator": None, "Producer": None, "CreationDate": None}
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight", pad_inches=0.02,
                metadata=meta)
    plt.close(fig)
    print(f"Saved to {path}")
