"""Convert the raw arrays written by ``julia_reference.jl`` (``small/`` and ``lens/``, each a
``manifest.txt`` of name, type and Julia shape, and one little-endian ``.bin`` per array)
into ``julia_small.npz`` and ``julia_lens.npz``, with Julia's 1-based indices made 0-based.

    python convert_julia_reference.py <folder holding small/ and lens/>
"""

from __future__ import annotations

import os
import sys

import numpy as np


def load(folder: str) -> dict:
    out = {}
    for line in open(os.path.join(folder, "manifest.txt")):
        name, typ, shape = line.split()
        dtype = np.int64 if typ == "Int64" else np.float64
        a = np.fromfile(os.path.join(folder, name + ".bin"), dtype=dtype)
        out[name] = a.reshape(tuple(int(s) for s in shape.split(",")), order="F")
    return out


def main(root: str) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    s = load(os.path.join(root, "small"))
    np.savez_compressed(os.path.join(here, "julia_small.npz"), v_true=s["v_true"],
                        stencil=s["stencil"], A_row=s["A_i"] - 1, A_col=s["A_j"] - 1,
                        A=s["A_re"] + 1j * s["A_im"], S_row=s["S_i"] - 1,
                        S_col=s["S_j"] - 1, S=s["S_re"], d=s["d_re"] + 1j * s["d_im"])
    lens = load(os.path.join(root, "lens"))
    np.savez_compressed(os.path.join(here, "julia_lens.npz"), stencil=lens["stencil"],
                        d=lens["d_re"] + 1j * lens["d_im"])


if __name__ == "__main__":
    main(sys.argv[1])
