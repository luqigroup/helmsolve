"""Sparse direct solves on the GPU with NVIDIA cuDSS (through ``nvmath-python``), as in
``mtsolve.solvers.cudss``.

The Helmholtz matrix keeps one sparsity pattern for every model, and the pattern is
symmetric, so ``A^H`` lives on the same CSR pattern with its values permuted and
conjugated. A :class:`CudssSystem` plans (reorders and analyzes) that pattern once and then
factors ``A`` for the forward solve and ``A^H`` for the adjoint solve, each by copying new
values into the planned matrix; every right-hand side of a solve goes in one call, as a
column-major block. Everything stays on the GPU as torch tensors.

**Install**: ``pip install -e .[gpu]``, or, to leave torch's CUDA libraries as they are,
``pip install --no-deps --target <folder> nvmath-python==1.1.0 nvidia-cudss-cu12==1.0.0.35
"cuda-bindings>=12.9.2,<13" "cuda-core>=0.5,<2" "cuda-pathfinder>=1.8.4,<2"`` and set
``HELMSOLVE_GPULIBS`` to that folder: it is put on ``sys.path`` and ``libcudss.so.1`` is
loaded from it before ``nvmath`` is imported.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import weakref

import numpy as np
import torch

from helmsolve.assembly import transpose_permutation

_LOCK = threading.Lock()
_ADV = None


def _nvmath():
    """``nvmath.sparse.advanced``, imported once (from ``HELMSOLVE_GPULIBS`` if set)."""
    global _ADV
    with _LOCK:
        if _ADV is None:
            root = os.path.expanduser(os.environ.get("HELMSOLVE_GPULIBS", ""))
            if root and os.path.isdir(root):
                if root not in sys.path:
                    sys.path.insert(0, root)
                lib = os.path.join(root, "nvidia", "cu12", "lib", "libcudss.so.1")
                if os.path.exists(lib):
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            try:
                from nvmath.sparse import advanced
            except ImportError as err:
                raise ImportError("solver='cudss' needs nvmath-python and cuDSS; see "
                                  "helmsolve/solvers/cudss.py") from err
            _ADV = advanced
    return _ADV


class CudssSystem:
    """One cuDSS solver for a fixed symmetric CSR pattern on ``device``, holding ``k``
    right-hand sides; :meth:`solve` factors and solves ``A x = b`` and
    :meth:`solve_adjoint` ``A^H x = b``, ``A`` given by its values on the pattern. The
    pattern is planned at the first factorization, with that matrix's values. A lock
    keeps each factorization and its solve together when threads share the system; cuDSS's
    memory is released by :meth:`free`, or when the system is collected."""

    def __init__(self, indptr, indices, k: int, device="cuda") -> None:
        _nvmath()
        self.device = torch.device(device)
        n = int(indptr.size - 1)
        self.n, self.k = n, int(k)
        self.perm = torch.from_numpy(transpose_permutation(indptr, indices)).to(self.device)
        self._ip = torch.from_numpy(np.asarray(indptr, np.int32))
        self._ix = torch.from_numpy(np.asarray(indices, np.int32))
        self.A = self.solver = None
        self.b = torch.zeros(self.k, n, dtype=torch.complex128, device=self.device).T
        self._lock = threading.Lock()
        self._finalizer = None

    def _plan(self, values: torch.Tensor) -> None:
        self.A = torch.sparse_csr_tensor(self._ip.to(self.device), self._ix.to(self.device),
                                         values.clone(), size=(self.n, self.n))
        self.solver = _ADV.DirectSolver(self.A, self.b)
        self._finalizer = weakref.finalize(self, self.solver.free)
        self.solver.plan()

    def free(self) -> None:
        """Release cuDSS's factors and workspace (planned again at the next solve)."""
        with self._lock:
            if self._finalizer is not None:
                self._finalizer()
            self.A = self.solver = self._finalizer = None

    def _run(self, values: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.shape != (self.n, self.k):
            raise ValueError(f"rhs must be ({self.n}, {self.k}); got {tuple(rhs.shape)}")
        with self._lock:
            if self.solver is None:
                self._plan(values)
            else:
                self.A.values().copy_(values)
            self.solver.factorize()
            self.b.copy_(rhs)
            return self.solver.solve().clone()

    def solve(self, values: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        """``A^-1 rhs`` for ``rhs`` ``(n, k)`` (factors ``A`` first)."""
        return self._run(values, rhs)

    def solve_adjoint(self, values: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        """``A^-H rhs`` (factors ``A^H`` first)."""
        return self._run(values[self.perm].conj(), rhs)
