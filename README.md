<h1 align="center">helmsolve: frequency-domain acoustic wave solves in 2-D and 3-D on CPU and GPU</h1>

`helmsolve` maps a squared-slowness model to frequency-domain acoustic (Helmholtz) data and
back: the forward solves, the adjoint gradient and the linearized map. The operator is also a
PyTorch layer, and every solve runs in double precision on CPU or GPU.

- **Discretization**: in 2-D the optimal 9-point stencil of [Chen, Cheng, Feng and Wu (2013)](https://global-sci.com/ijnam/article/view/10107),
  and in 3-D the same construction on 27 points: each second derivative averaged over the
  neighbouring lines and the mass spread over the neighbours, with the weights fitted to
  the grid's range of points per wavelength over every direction. A perfectly matched layer
  surrounds the model, and sources and receivers sit anywhere on the grid through the
  Kaiser-windowed sinc of Hicks (2002, Geophysics 67(1), 156–166).
- **Solvers**: SuperLU on CPU, with the unknowns in a nested-dissection order and threads
  over models and frequencies, or NVIDIA cuDSS on GPU. One factorization per model and
  frequency serves every source, and the fused misfit and gradient on the GPU stay on the
  device from the matrix to the gradient.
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
pip install -e .[gpu]     # adds nvmath-python and cuDSS for solver="cudss"
```

To keep torch's CUDA libraries untouched, install the GPU packages into a separate folder
and set `HELMSOLVE_GPULIBS` to it (see `helmsolve/solvers/cudss.py`).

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
the physical grid and `grid.pad_adjoint` brings a gradient back. Pass `solver="cudss"` to
solve on the GPU, and a batch `(B, Ne)` of models to solve them on `workers` threads. In 3-D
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
```

Any config field can be overridden on the command line, for example
`python scripts/gaussian_lens.py --solver cudss`.

## Performance

<p align="center"><img src="docs/figures/benchmark.png" width="90%"></p>

Measured with `scripts/benchmark.py` on one NVIDIA RTX 2000 Ada (16 GB) and an 8-core Intel
Xeon w3-2525, in double precision. Left: one misfit and its gradient (50 sources at 4 Hz, a
forward and an adjoint solve each) on finer and finer grids of the lens's 2 km square. With
cuDSS on the GPU it is seven to ten times faster than on one CPU core. There SuperLU is
within 16% of the factorization and solves of the Julia code (UMFPACK, one core, timed by
`scripts/julia_timing.jl`; `docs/julia_times.json`) up to 200,000 unknowns, and a third
slower on the two largest grids. Right: the time per gradient over a
batch of eight models on 240 x 240 grids with CPU threads; the triangular solves share the
memory bandwidth, so eight threads are about three times as fast as one. Models and frequencies
are independent, so they can also be spread over processes, nodes or GPUs.

## Tests

```bash
pytest tests/ -v
```

The tests check the 2-D stencil, matrix, sources and data against the Julia code
(`tests/data/julia_reference.jl`), a point source in a constant medium against the exact
Green's function in 2-D and 3-D, the 3-D stencil's phase error, and in 2-D and 3-D the
adjoint identity, the gradient against finite differences, the torch layer, and the GPU path
against the CPU.

## Questions

Please contact alisk@ucf.edu for questions.
