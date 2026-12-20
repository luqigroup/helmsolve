"""Frequency-domain acoustic wave (Helmholtz) forward and adjoint solves in 2-D and 3-D on
CPU and GPU, as differentiable PyTorch layers."""

from helmsolve.acquisition import placement, ricker_spectrum, transmission_geometry
from helmsolve.assembly import HelmholtzMatrix
from helmsolve.grid import PMLGrid
from helmsolve.models import gaussian_lens, slowness, velocity
from helmsolve.operator import Helmholtz
from helmsolve.stencil import Stencil, optimal_stencil, points_per_wavelength, standard_stencil

__version__ = "0.3.0"

Helmholtz2D = Helmholtz  # the name before 0.2.0

__all__ = ["Helmholtz", "HelmholtzMatrix", "PMLGrid", "Stencil", "gaussian_lens",
           "optimal_stencil", "placement", "points_per_wavelength", "ricker_spectrum",
           "slowness", "standard_stencil", "transmission_geometry", "velocity"]
