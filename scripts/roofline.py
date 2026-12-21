"""Roofline of the solver's kernels in single precision on this machine: the measured peaks
(complex64 matrix product, memory copy) of its CPU and, when there is one, its GPU, against
the rate and arithmetic intensity reached by the factorization, the triangular solves and
the sparse product of the 3-D lens problem on finer and finer grids.

Counts. The factorization's flops are PARDISO's own count for its ordering (real
operations, four per complex multiply or add), its bytes the factors written once; the
solves' flops are ``8 nnz(LU) k`` for ``k`` right-hand sides, their bytes the factors read
once plus the right-hand sides read and written; the sparse product's ``8 nnz(A) k`` and
``12 nnz(A) + 16 n k``. On the GPU, cuDSS orders the matrix itself, so its factorization's
flops are those of PARDISO's ordering (an estimate) and its factors' bytes cuDSS's own
count. The intensities count each byte once, so they are upper bounds and the points sit
at or right of where a traffic count would put them.

Config: roofline.json. Each machine writes its own ``roofline_<host>.json`` once every size
is measured (``roofline_<host>.partial.json`` until then); the plot phase draws every
machine's file found in the experiment's folder.

    HELMSOLVE_GPULIBS=/path/to/gpulibs HELMSOLVE_CPULIBS=/path/to/site-packages \\
        python scripts/roofline.py
"""

from __future__ import annotations

import glob
import json
import os
import socket
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import scipy.sparse as sp
import torch
from projorg import checkpointsdir, plotsdir, setup_environment, upload_to_cloud

from helmsolve import PMLGrid, gaussian_lens, optimal_stencil, points_per_wavelength, slowness
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.utils.plotting import GPU, PARDISO, apply_style, save

CONFIG_FILE = "roofline.json"
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")


def _best(fn, repeat: int) -> float:
    """Shortest wall time of ``fn`` over ``repeat`` calls after a warm-up."""
    fn()
    out = []
    for _ in range(repeat):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return min(out)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peaks(device: str, n: int, mbytes: int, repeat: int) -> dict:
    """Measured complex64 matrix-product rate (GFLOP/s, real operations) and copy
    bandwidth (GB/s, read plus write) on ``device``."""
    a = torch.randn(n, n, dtype=torch.complex64, device=device)
    t = _best(lambda: a @ a, repeat)
    x = torch.empty(mbytes * 2 ** 20 // 4, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    tc = _best(lambda: y.copy_(x), repeat)
    return dict(gflops=8 * n ** 3 / t / 1e9, bandwidth=2 * x.numel() * 4 / tc / 1e9)


def lens_matrix(n: int, a) -> tuple[HelmholtzMatrix, np.ndarray]:
    h = a.extent / n
    grid = PMLGrid((n, n, n), (h, h, h), pml=a.pml)
    v = gaussian_lens((n, n, n), h, width_x=0.125, width_z=0.25)
    st = optimal_stencil(*points_per_wavelength(v.min(), v.max(), h, a.frequency, a.frequency),
                         ndim=3)
    mat = HelmholtzMatrix(grid, st, a.frequency)
    return mat, mat.values(grid.pad(grid.flat(slowness(v))))


HOSTS = {"stokes-sapphirerapids": "Sapphire Rapids", "newton-v100": "GPU node"}


def _gpu_name(name: str) -> str:
    """``NVIDIA RTX 2000 Ada Generation`` as ``RTX 2000 Ada``, ``Tesla V100-PCIE-16GB`` as
    ``V100 16 GB``."""
    for a, b in (("NVIDIA ", ""), (" Generation", ""), ("Tesla ", ""), ("-PCIE-16GB", " 16 GB"),
                 ("-PCIE-32GB", " 32 GB"), ("-SXM2-16GB", " 16 GB"), ("-SXM2-32GB", " 32 GB")):
        name = name.replace(a, b)
    return name


def _solve_point(nnz_lu, n, k, t):
    flops, bytes_ = 8.0 * nnz_lu * k, 8.0 * nnz_lu + 16.0 * n * k
    return dict(gflops=flops / t / 1e9, intensity=flops / bytes_, seconds=t)


def _spmv_point(nnz, n, k, t):
    flops, bytes_ = 8.0 * nnz * k, 12.0 * nnz + 16.0 * n * k
    return dict(gflops=flops / t / 1e9, intensity=flops / bytes_, seconds=t)


def cpu_kernels(mat, values, a) -> dict:
    from helmsolve.solvers.pardiso import _pydiso
    mkl = _pydiso()
    mkl.set_mkl_pardiso_threads(a.cpu_threads)
    A = sp.csr_matrix((values.astype(np.complex64), mat.indices, mat.indptr), shape=mat.shape)
    s = mkl.MKLPardisoSolver(A, matrix_type="complex_structurally_symmetric",
                             report_mflops=True, factor=True)
    # PARDISO keeps these counts in 32-bit integers: nnz(L+U) wraps to a negative number
    # past 2^31 (about 1.4 million unknowns in 3-D), so read them modulo 2^32; past 2^32 the
    # count would wrap again, which the check below catches only partly
    flops = float(int(s.iparm[18]) % 2 ** 32) * 1e6
    nnz_lu = float(int(s.iparm[17]) % 2 ** 32)
    if not mat.nnz <= nnz_lu < 2.0 ** 32:
        raise ValueError(f"PARDISO's count of nnz(L+U), {nnz_lu:.4g}, is out of range")
    tf = _best(lambda: s.refactor(A), a.repeat)
    n, k = mat.shape[0], a.rhs
    b = (np.random.default_rng(0).standard_normal((n, k)) + 0j).astype(np.complex64)
    ts = _best(lambda: s.solve(b), a.repeat)
    torch.set_num_threads(a.cpu_threads)
    At = torch.sparse_csr_tensor(torch.from_numpy(mat.indptr.astype(np.int64)),
                                 torch.from_numpy(mat.indices.astype(np.int64)),
                                 torch.from_numpy(A.data), size=mat.shape)
    bt = torch.from_numpy(b)
    tm = _best(lambda: At @ bt, a.repeat)
    return dict(flops=flops, nnz_lu=nnz_lu,
                factor=dict(gflops=flops / tf / 1e9, intensity=flops / (8 * nnz_lu), seconds=tf),
                solve=_solve_point(nnz_lu, n, k, ts), spmv=_spmv_point(mat.nnz, n, k, tm))


def gpu_kernels(mat, values, flops, a) -> dict | None:
    from helmsolve.solvers.cudss import CudssSystem
    dev = torch.device("cuda")
    n, k = mat.shape[0], a.rhs
    system = CudssSystem(mat.indptr, mat.indices, k, torch.complex64, dev)
    vt = torch.from_numpy(values).to(dev, torch.complex64)
    try:
        system.factorize(vt)
    except Exception as err:
        from helmsolve.solvers.cudss import out_of_memory
        if not out_of_memory(err):
            raise
        system.free()
        return None
    nnz_lu = float(system.solver.factorization_info.lu_nnz)
    tf = _best(lambda: system.factorize(vt), a.repeat)
    b = torch.randn(n, k, dtype=torch.complex64, device=dev)
    ts = _best(lambda: system.solve(b), a.repeat)
    At = torch.sparse_csr_tensor(torch.from_numpy(mat.indptr.astype(np.int64)),
                                 torch.from_numpy(mat.indices.astype(np.int64)),
                                 torch.from_numpy(values.astype(np.complex64)),
                                 size=mat.shape).to(dev)
    tm = _best(lambda: At @ b, a.repeat)
    system.free()
    return dict(nnz_lu=nnz_lu,
                factor=dict(gflops=flops / tf / 1e9, intensity=flops / (8 * nnz_lu), seconds=tf),
                solve=_solve_point(nnz_lu, n, k, ts), spmv=_spmv_point(mat.nnz, n, k, tm))


class Roofline:
    def __init__(self, args):
        self.args = args
        self.dir = checkpointsdir(args.experiment)
        self.host = args.host or socket.gethostname().split(".")[0]

    def train(self):
        a = self.args
        torch.set_num_threads(a.cpu_threads)
        gpu = torch.cuda.is_available()
        out = dict(host=self.host, cpu_threads=a.cpu_threads,
                   cpu=dict(peaks=peaks("cpu", a.gemm_n, a.copy_mbytes, a.repeat), sizes=[]))
        if gpu:
            out["gpu"] = dict(name=torch.cuda.get_device_name(0),
                              peaks=peaks("cuda", a.gemm_n, a.copy_mbytes, a.repeat), sizes=[])
        print(json.dumps({k: v["peaks"] for k, v in out.items() if isinstance(v, dict)}),
              flush=True)
        path = os.path.join(self.dir, f"roofline_{self.host}.json")
        partial = path.replace(".json", ".partial.json")   # renamed when every size is done
        for n in a.sizes:
            mat, values = lens_matrix(n, a)
            row = dict(n=n, unknowns=mat.shape[0], **cpu_kernels(mat, values, a))
            out["cpu"]["sizes"].append(row)
            if gpu:
                g = gpu_kernels(mat, values, row["flops"], a)
                if g is not None:
                    out["gpu"]["sizes"].append(dict(n=n, unknowns=mat.shape[0], **g))
            print(n, mat.shape[0], {d: {kk: round(v[kk]["gflops"], 1)
                                        for kk in ("factor", "solve", "spmv")}
                                    for d, v in (("cpu", row),) + ((("gpu", g),) if gpu and g
                                                                   else ())}, flush=True)
            json.dump(out, open(partial, "w"), indent=1)
        os.replace(partial, path)

    def load_checkpoint(self):
        files = sorted(f for f in glob.glob(os.path.join(self.dir, "roofline_*.json"))
                       if not f.endswith(".partial.json"))
        if not files:
            raise ValueError(f"No roofline_*.json in {self.dir}")
        self.results = [json.load(open(f)) for f in files]

    def visualize(self):
        """CPUs on the top row, GPUs below, the legend in the spare panel."""
        apply_style()
        order = {"workstation": 0, "stokes-sapphirerapids": 1, "newton-v100": 2}
        results = sorted(self.results, key=lambda r: (order.get(r["host"], 9), r["host"]))
        cpus = [(f"{HOSTS.get(r['host'], r['host'])}, {r['cpu_threads']} CPU threads",
                 r["cpu"], PARDISO) for r in results]
        gpus = [(f"{HOSTS.get(r['host'], r['host'])}, {_gpu_name(r['gpu']['name'])}",
                 r["gpu"], GPU) for r in results if "gpu" in r]
        cols = max(len(cpus), len(gpus) + 1) if gpus else len(cpus)
        rows = 2 if gpus else 1
        fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.95 * rows),
                                 layout="constrained", squeeze=False, sharex=True, sharey="row")
        cells = [(axes[0, k], p) for k, p in enumerate(cpus)]
        cells += [(axes[1, k], p) for k, p in enumerate(gpus)]
        top = max(s["factor"]["intensity"] for _, (_, d, _) in cells for s in d["sizes"])
        intensity = np.logspace(np.log10(5), np.log10(1.2 * top), 200)
        for ax, (title, d, color) in cells:
            pk = d["peaks"]
            ax.loglog(intensity, np.minimum(pk["gflops"], pk["bandwidth"] * intensity), "k-",
                      lw=0.8)
            # one point per grid, joined in the order of size
            for kernel, marker in (("factor", "o"), ("solve", "^")):
                pts = [s[kernel] for s in d["sizes"]]
                ax.loglog([p["intensity"] for p in pts], [p["gflops"] for p in pts],
                          marker + "-", color=color, ms=2.5, lw=0.6,
                          mfc="none" if kernel == "solve" else color)
            ax.set_title(title)
            ax.set_xlabel("flops per byte")
            ax.xaxis.set_tick_params(labelbottom=True)
        for r in range(rows):
            axes[r, 0].set_ylabel("GFLOP/s")
        handles = [Line2D([], [], color="k", lw=0.8, label="measured single-precision peaks"),
                   Line2D([], [], color="k", marker="o", lw=0.6, ms=2.5,
                          label="factorization, one point per grid"),
                   Line2D([], [], color="k", marker="^", lw=0.6, ms=2.5, mfc="none",
                          label="solves, one point per grid")]
        spare = [axes[r, k] for r in range(rows) for k in range(cols)
                 if (r == 0 and k >= len(cpus)) or (r == 1 and k >= len(gpus))]
        for ax in spare:
            ax.set_axis_off()
        if spare:
            spare[-1].legend(handles=handles, loc="center")
        else:
            fig.legend(handles=handles, loc="outside lower center", ncol=3)
        save(fig, os.path.join(plotsdir(self.args.experiment), "roofline.png"))


if __name__ == "__main__":
    args = setup_environment(CONFIG_FILE,
                             ignore_arg_list=["experiment_name", "phase", "upload", "host",
                                              "cpu_threads", "sizes", "repeat"],
                             sequence_args_and_types=[("sizes", int)])
    exp = Roofline(args)
    if args.phase == "train":
        exp.train()
    exp.load_checkpoint()
    exp.visualize()
    if args.upload:
        upload_to_cloud(args)
