"""A fill-reducing order of the unknowns of a structured grid by geometric nested dissection.

The grid is cut in two along its longest axis by one plane of points, which no stencil
neighbour of the 9- or 27-point schemes crosses; the two halves are ordered first,
recursively, and the plane last, down to blocks of ``leaf`` points per axis, ordered
naturally, with no graph partitioner. On an ``n^d`` grid the factors then hold ``O(n^2
log n)`` entries in 2-D (George, 1973, SIAM J. Numer. Anal. 10(2), 345-363) and ``O(n^4)`` in
3-D.
"""

from __future__ import annotations

import numpy as np


def nested_dissection(shape: tuple[int, ...], leaf: int = 8) -> np.ndarray:
    """A permutation of the ``prod(shape)`` points (flattened with the first axis fastest):
    ``order[k]`` is the point eliminated ``k``-th."""
    shape = tuple(int(v) for v in shape)
    blocks: list[np.ndarray] = []

    def block(lo, hi):
        axes = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
        return np.ravel_multi_index(axes, shape, order="F").ravel(order="F")

    stack = [(tuple(0 for _ in shape), shape, False)]
    while stack:                  # depth first, left half, right half, then the plane
        lo, hi, is_plane = stack.pop()
        sizes = [b - a for a, b in zip(lo, hi)]
        if min(sizes) <= 0:
            continue
        if is_plane or max(sizes) <= leaf:
            blocks.append(block(lo, hi))
            continue
        a = int(np.argmax(sizes))
        mid = (lo[a] + hi[a]) // 2
        left_hi = list(hi)
        left_hi[a] = mid
        right_lo = list(lo)
        right_lo[a] = mid + 1
        plane_lo, plane_hi = list(lo), list(hi)
        plane_lo[a], plane_hi[a] = mid, mid + 1
        stack.append((tuple(plane_lo), tuple(plane_hi), True))
        stack.append((tuple(right_lo), tuple(hi), False))
        stack.append((tuple(lo), tuple(left_hi), False))
    return np.concatenate(blocks)
