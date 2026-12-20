"""Sparse direct solves on the GPU with NVIDIA cuDSS (through ``nvmath-python``), in single
or double precision, as in ``mtsolve.solvers.cudss``.

The Helmholtz matrix keeps one sparsity pattern for every model, so a :class:`CudssSystem`
plans (reorders and analyzes) the pattern once and then factors each new model by copying
its values into the planned matrix. The adjoint solve uses ``A``'s factors through cuDSS's
conjugate-transposed solve mode (cuDSS 1.0), so a gradient costs one factorization. Every
right-hand side of a solve goes in one call, as a column-major block. With
``hybrid=True`` cuDSS keeps the factors in host memory and streams them through the GPU,
for systems whose factors do not fit on the device; its device memory is capped at three
quarters of what is free when the pattern is planned (cuDSS's own estimate does not count
what torch holds, and fails). Otherwise a system whose factors need more device memory than
is free raises :class:`MemoryError` once the pattern is planned, before the factorization
(where cuDSS's own errors are less clear). Everything stays on the GPU as torch tensors.

**Superpanels.** In single precision cuDSS 1.0.0's default merging of supernodes into
superpanels gives wrong factors of these matrices once they are large (3-D lens at 8 Hz:
relative residual 0.05 at 64,000 unknowns, 0.9 at 440,000, against 1e-6 to 4e-5 without it;
double precision is right either way), so it is turned off in single precision, at about a
third more time to factor.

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

_LOCK = threading.Lock()
_NV = None


def _nvmath():
    """``(nvmath.sparse.advanced, nvmath.bindings.cudss)``, imported once (from
    ``HELMSOLVE_GPULIBS`` if set)."""
    global _NV
    with _LOCK:
        if _NV is None:
            root = os.path.expanduser(os.environ.get("HELMSOLVE_GPULIBS", ""))
            if root and os.path.isdir(root):
                if root not in sys.path:
                    sys.path.insert(0, root)
                lib = os.path.join(root, "nvidia", "cu12", "lib", "libcudss.so.1")
                if os.path.exists(lib):
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            try:
                from nvmath.bindings import cudss
                from nvmath.sparse import advanced
            except ImportError as err:
                raise ImportError("solver='cudss' needs nvmath-python and cuDSS; see "
                                  "helmsolve/solvers/cudss.py") from err
            _NV = advanced, cudss
    return _NV


def out_of_memory(err: BaseException) -> bool:
    """Whether ``err`` says the GPU ran out of memory: helmsolve's own check, torch's, or
    cuDSS's ``ALLOC_FAILED``."""
    return (isinstance(err, (MemoryError, torch.cuda.OutOfMemoryError))
            or "ALLOC_FAILED" in str(err))


class CudssSystem:
    """One cuDSS solver for a fixed CSR pattern on ``device``, in ``dtype``, for up to ``k``
    right-hand sides: :meth:`factorize` factors ``A`` given its values on the pattern (the
    first call plans the pattern with those values), :meth:`solve` solves with ``A`` or
    ``A^H``. cuDSS's memory is released by :meth:`free`, or when the system is collected."""

    def __init__(self, indptr, indices, k: int, dtype, device="cuda",
                 hybrid: bool = False) -> None:
        self.adv, self.bind = _nvmath()
        self.device = torch.device(device)
        self.n, self.k, self.dtype, self.hybrid = int(indptr.size - 1), int(k), dtype, hybrid
        self._ip = torch.from_numpy(np.asarray(indptr, np.int32)).to(self.device)
        self._ix = torch.from_numpy(np.asarray(indices, np.int32)).to(self.device)
        self.A = self.solver = self._finalizer = None
        self.b = torch.zeros(self.k, self.n, dtype=dtype, device=self.device).T
        self._mode = np.zeros(1, self.bind.get_config_param_dtype(
            self.bind.ConfigParam.SOLVE_MODE))

    def _plan(self, values: torch.Tensor) -> None:
        self.A = torch.sparse_csr_tensor(self._ip, self._ix, values.clone(),
                                         size=(self.n, self.n))
        execution = None
        if self.hybrid:
            free, _ = torch.cuda.mem_get_info(self.device)
            execution = self.adv.ExecutionCUDA(
                hybrid_memory_mode_options=self.adv.HybridMemoryModeOptions(
                    hybrid_memory_mode=True, hybrid_device_memory_limit=int(0.75 * free)))
        self.solver = self.adv.DirectSolver(self.A, self.b, execution=execution)
        self._finalizer = weakref.finalize(self, self.solver.free)
        try:
            if self.dtype == torch.complex64:
                self.solver.plan_config.use_superpanels = 0     # module docstring
            self.solver.plan()
            if not self.hybrid:
                need = int(self.solver.plan_info.memory_estimates.peak_device_memory)
                free, _ = torch.cuda.mem_get_info(self.device)
                if need > free:
                    raise MemoryError(
                        f"cuDSS needs {need / 2 ** 30:.2f} GiB on {self.device} for the "
                        f"factors, {free / 2 ** 30:.2f} GiB are free: use "
                        "gpu_memory='hybrid', single precision or a smaller grid")
        except BaseException:
            self.free()             # planned again at the next factorization
            raise

    def free(self) -> None:
        """Release cuDSS's factors and workspace (planned again at the next factorization)."""
        if self._finalizer is not None:
            self._finalizer()
        self.A = self.solver = self._finalizer = None

    def factorize(self, values: torch.Tensor) -> None:
        """Factors of the matrix with ``values`` (``(nnz,)``, cast to the system's dtype)."""
        values = values.to(self.dtype)
        if self.solver is None:
            self._plan(values)
        else:
            self.A.values().copy_(values)
        self.solver.factorize()

    def solve(self, rhs: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        """``A^-1 rhs`` (``A^-H rhs`` with ``adjoint``) for ``rhs`` ``(n, j)``, ``j <= k``."""
        j = rhs.shape[1]
        if rhs.shape[0] != self.n or j > self.k:
            raise ValueError(f"rhs must be ({self.n}, <= {self.k}); got {tuple(rhs.shape)}")
        self.b[:, :j].copy_(rhs)
        if j < self.k:
            self.b[:, j:].zero_()
        mode = self.bind.SolveMode
        self._mode[0] = mode.CONJUGATE_TRANSPOSE if adjoint else mode.NORMAL
        self.bind.config_set(self.solver.config_ptr, self.bind.ConfigParam.SOLVE_MODE,
                             self._mode.ctypes.data, self._mode.itemsize)
        return self.solver.solve()[:, :j].clone()


class Cudss:
    """cuDSS for a :class:`~helmsolve.assembly.HelmholtzMatrix`'s CSR pattern on one
    device, in the matrix's own order (``order`` is ``None``); one system per slot."""

    order = None

    def __init__(self, mat, k: int, device="cuda", hybrid: bool = False) -> None:
        _nvmath()
        self.indptr, self.indices, self.k = mat.indptr, mat.indices, int(k)
        self.device, self.hybrid = torch.device(device), bool(hybrid)
        self._systems = []

    def factorize(self, values: torch.Tensor, dtype, slot) -> None:
        """Factors of ``A`` in ``dtype`` into ``slot.factor``, reusing the slot's planned
        system when it has one of this precision."""
        if slot.factor is None or slot.factor.dtype != dtype:
            if slot.factor is not None:
                slot.factor.free()
            slot.factor = CudssSystem(self.indptr, self.indices, self.k, dtype, self.device,
                                      self.hybrid)
            self._systems.append(weakref.ref(slot.factor))
        slot.factor.factorize(values)

    def release(self, slot) -> None:
        """Keep the system: its plan serves the slot's next model."""

    def close(self) -> None:
        """Free every system's factors and workspace."""
        for ref in self._systems:
            system = ref()
            if system is not None:
                system.free()
        self._systems = []
