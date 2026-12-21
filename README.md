<h1 align="center">helmsolve: frequency-domain acoustic wave solves in 2-D and 3-D on CPU and GPU</h1>

`helmsolve` maps a squared-slowness model to frequency-domain acoustic (Helmholtz) data and
back: the forward solves, the adjoint gradient and the linearized map. The operator is also a
PyTorch layer, and it solves in single precision by default, or in double, on CPU or GPU.

- **Discretization**: in 2-D the optimal 9-point stencil of [Chen, Cheng, Feng and Wu (2013)](https://global-sci.com/ijnam/article/view/10107),
  and in 3-D the same construction on 27 points: each second derivative averaged over the
  neighbouring lines and the mass spread over the neighbours, with the weights fitted to
  the grid's range of points per wavelength over every direction. A perfectly matched layer
  surrounds the model, and sources and receivers sit anywhere on the grid through the
  Kaiser-windowed sinc of Hicks (2002, Geophysics 67(1), 156–166).
- **Solvers**: SuperLU (one core per factorization) or Intel MKL PARDISO (many cores) on
  CPU, and NVIDIA cuDSS on GPU. One factorization per model and frequency serves every
  source and the adjoint solves of the gradient, and on the GPU the misfit and gradient stay
  on the device from the matrix to the gradient.
- **Reference**: the operator is a port of the Julia code of
  [SVGDADMMSampler.jl](https://github.com/luqigroup/SVGDADMMSampler.jl), and the tests check
  its matrix, its sources and its data against that code.

<p align="center">
  <img src="docs/figures/wavefield.png" width="40%"><br>
  <em>The real part of a 4 Hz wavefield from a source at the top through a slow Gaussian lens, the example of SVGDADMMSampler.jl.</em>
</p>

<p align="center">
  <img src="docs/figures/inversion.png" width="100%"><br>
  <em>The lens recovered by L-BFGS-B through the misfit and gradient of <code>Helmholtz</code>, from 2 to 6 Hz, and the velocity along the dotted line.</em>
</p>

<p align="center">
  <img src="docs/figures/wavefield_3d.png" width="90%"><br>
  <em>An 8 Hz wavefield in 3-D: a source at the centre of the top face of a 1 km cube, through a slow Gaussian lens (outline), on two vertical slices through the lens and a horizontal one below it.</em>
</p>

## Installation

```bash
git clone https://github.com/luqigroup/helmsolve
cd helmsolve/
pip install -e .          # CPU
pip install -e .[pardiso] # adds pydiso and MKL for solver="pardiso"
pip install -e .[gpu]     # adds nvmath-python and cuDSS for solver="cudss"
```

To keep the environment's own libraries untouched, the PARDISO and GPU packages can go into
separate folders, named by `HELMSOLVE_CPULIBS` (a `site-packages` folder, for example from
`pip install --prefix`) and `HELMSOLVE_GPULIBS` (a `pip install --target` folder); see
`helmsolve/solvers/pardiso.py` and `helmsolve/solvers/cudss.py`.

## Usage

```python
import numpy as np, torch
from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry)

grid = PMLGrid((200, 200), (10.0, 10.0), pml=20)        # 2 km square, 10 m spacing
v = gaussian_lens()                                     # km/s, (nz, nx)
stencil = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 10.0, 4.0, 4.0))
op = Helmholtz(grid, [4.0], *transmission_geometry(grid), stencil)

m = torch.tensor(grid.pad(grid.flat(slowness(v))), requires_grad=True)
d = op(m)                  # (n_freq, n_receivers, n_sources, 2), real and imaginary parts
d.square().sum().backward()     # m.grad by adjoint solves

# or, without torch: misfit, gradient and data in one pass
observed = op.data(m.detach().numpy())[0]       # complex, (n_freq, n_receivers, n_sources)
value, grad, data = op.misfit(1.01 * m.detach().numpy(), observed, sd=0.1)
```

The model lives on the grid extended by the absorbing layers; `grid.pad` extends a model of
the physical grid and `grid.pad_adjoint` brings a gradient back. A batch `(B, Ne)` of models
is solved at once. The options trade time, memory and accuracy:

- `precision="single"` (default) or `"double"`, and `refine=k` steps of iterative refinement
  with the factors in single precision and the residual in double (by default one step in
  single precision, none in double). Single precision halves the factors' memory, and on
  GPUs whose double precision is slow it is many times faster. On the lens example at its
  noise level (`1e-5` of the largest datum) single-precision solves without refinement err
  by about the noise, and near the true model their gradient is mostly rounding; one step
  brings the data to `1e-5` of the noise. `refine=0` is for noisier data.
- `solver="superlu"`, `"pardiso"` (with `threads`) or `"cudss"` (with `device`, one GPU
  or a list); `workers` threads share the models and frequencies on the CPU.
- `source_block`: the sources solved at a time, which bounds the wavefields in memory.
- `gpu_memory="hybrid"`: cuDSS keeps its factors in host memory, for grids whose factors do
  not fit on the GPU.
- `reuse_tol`: the factors of the last model at each frequency serve the next one, by
  iterative refinement, while its residual falls below this tolerance, as for the small
  steps of a sampler; `op.counts` counts factorizations and reuses.
- `helmsolve.distributed.misfit` splits the models and frequencies over the processes of a
  `torch.distributed` group (nodes or GPUs) and sums the misfit and gradient.

In 3-D
the grid, the model and the positions take a third axis, `y`, and the stencil is fitted with
`ndim=3`:

```python
grid = PMLGrid((48, 48, 48), (20.0, 20.0, 20.0), pml=10)
v = gaussian_lens((48, 48, 48), 20.0, width_x=0.125, width_z=0.25)
stencil = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 20.0, 8.0, 8.0), ndim=3)
op = Helmholtz(grid, [8.0], *transmission_geometry(grid, n_sources=4), stencil, solver="cudss")
```

## Examples

Each script reads its config in `configs/` and writes its figures under `plots/`.

```bash
python scripts/gaussian_lens.py      # data, a wavefield and an inversion of the lens
python scripts/gaussian_lens_3d.py   # a 3-D wavefield through a lens (GPU by default)
python scripts/benchmark.py          # run time on CPU and GPU (needs a CUDA device)
python scripts/roofline.py           # flop rates against this machine's peaks
```

Any config field can be overridden on the command line, for example
`python scripts/gaussian_lens.py --solver cudss`.

## Performance

<p align="center"><img src="docs/figures/benchmark.png" width="90%"></p>

Measured with `scripts/benchmark.py` on one NVIDIA RTX 2000 Ada (16 GB) and an 8-core Intel
Xeon w3-2525, in single precision with one refinement step (the default). Top: one misfit
and its gradient (the forward and adjoint solves of every source at 4 Hz, one
factorization) on finer and finer grids of the lens, a 2 km square in 2-D and a 1 km cube in
3-D. On the GPU, cuDSS is about 30 times faster than SuperLU on one core and six times
faster than PARDISO on eight cores in 2-D, and about three times faster than PARDISO in
3-D. Bottom left: the time per gradient over a batch of eight 2-D models against the number
of CPU threads (models spread over SuperLU's workers, PARDISO one model at a time on all
threads); eight threads are about four times as fast as one, since the triangular solves
share the memory bandwidth. Bottom right: 3-D on the GPU until its 16 GB run out. Double
precision stops below 512,000 unknowns and is seven times slower (the card's double
precision is slow); single precision reaches 681,472 unknowns, and with its factors in host
memory 884,736.

<p align="center"><img src="docs/figures/roofline.png" width="90%"></p>

`scripts/roofline.py` places the 3-D kernels against each machine's measured peaks (a
complex single-precision matrix product and a memory copy): flop rate against flops per
byte, with PARDISO's flop count of the factorization (on the GPU too, where cuDSS orders
the matrix itself, so its rate there is an estimate) and the factors' size. The machines
are the workstation above, a 48-core Intel Sapphire Rapids node and a GPU node with 16 CPU
threads and a V100 (16 GB), both on university clusters; `slurm/roofline_submit_all.sh` runs the script on the two
cluster nodes. The factorization is compute bound. On the CPUs it reaches a quarter to a
half of the peak, near a half on the larger grids of the two cluster nodes; on the GPUs, an
eighth to a quarter. The 48-core node factors 1.4 million unknowns (96 cubed) in 43 s. The
solves' intensity counts each byte of the factors once for all 25 right-hand sides, so it
is an upper bound; there they sit near each machine's knee and reach 3% to 19% of the roof:
the steps of a triangular solve wait on each other, so they fill neither the memory
bandwidth nor the arithmetic units. Each point is one grid, from 24 to 96 points a side.

## Tests

```bash
pytest tests/ -v
```

The tests check the 2-D stencil, matrix, sources and data against the Julia code
(`tests/data/julia_reference.jl`), a point source in a constant medium against the exact
Green's function in 2-D and 3-D, the 3-D stencil's phase error, and in 2-D and 3-D the
adjoint identity, the gradient against finite differences, the torch layer, and the GPU path
against the CPU. They also check every option against double-precision SuperLU: single
precision and its refinement, blocks of sources, reuse of factors (one set per model of a
batch), PARDISO, several GPUs, factors in host memory, the error when the GPU's memory is
short, a failing worker, and the misfit summed over processes. Set `HELMSOLVE_CPULIBS` and
`HELMSOLVE_GPULIBS` when the PARDISO and GPU packages live in their own folders; tests whose
solver is missing are skipped.

A point source injected at a node, here as in the Julia code, radiates with an amplitude off
by the inverse of the stencil's mass factor: about 8% at 6.7 points per wavelength, less on
finer grids. Data computed with the same operator are consistent with each other, which
is what an inversion needs.

## Questions

Please contact alisk@ucf.edu for questions.
