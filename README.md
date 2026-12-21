<h1 align="center">helmsolve: frequency-domain acoustic wave solves in 2-D and 3-D on CPU and GPU</h1>

`helmsolve` maps a squared-slowness model to frequency-domain acoustic data and back: the
forward solves, the adjoint gradient and a PyTorch layer. It solves in single precision by
default, with SuperLU or PARDISO on CPU and cuDSS on GPU.

<p align="center">
  <img src="docs/figures/inversion.png" width="100%"><br>
  <em>A slow lens recovered by L-BFGS through the misfit and its gradient.</em>
</p>

<p align="center">
  <img src="docs/figures/wavefield_3d.png" width="90%"><br>
  <em>An 8 Hz wavefield in 3-D through a slow lens.</em>
</p>

## Installation

```bash
git clone https://github.com/luqigroup/helmsolve
cd helmsolve/
pip install -e .          # CPU
pip install -e .[pardiso] # adds solver="pardiso"
pip install -e .[gpu]     # adds solver="cudss"
```

## Usage

```python
import torch
from helmsolve import (Helmholtz, PMLGrid, gaussian_lens, optimal_stencil,
                       points_per_wavelength, slowness, transmission_geometry)

grid = PMLGrid((200, 200), (10.0, 10.0), pml=20)
v = gaussian_lens()
stencil = optimal_stencil(*points_per_wavelength(v.min(), v.max(), 10.0, 4.0, 4.0))
op = Helmholtz(grid, [4.0], *transmission_geometry(grid), stencil)

m = torch.tensor(grid.pad(grid.flat(slowness(v))), requires_grad=True)
d = op(m)                     # data at the receivers
d.square().sum().backward()   # m.grad by adjoint solves
```

## Examples

```bash
python scripts/gaussian_lens.py      # 2-D data, wavefield and inversion
python scripts/gaussian_lens_3d.py   # 3-D wavefield
python scripts/benchmark.py          # run time
python scripts/roofline.py           # flop rates against the machine's peaks
```

## Performance

<p align="center"><img src="docs/figures/benchmark.png" width="90%"></p>

<p align="center"><img src="docs/figures/roofline.png" width="90%"></p>

Time per gradient on a workstation, and flop rates on it and on two cluster nodes, in single
precision.

## Tests

```bash
pytest tests/
```

## Questions

Please contact alisk@ucf.edu for questions.
