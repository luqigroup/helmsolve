"""The misfit and gradient of :class:`~helmsolve.Helmholtz` over the processes of a
``torch.distributed`` group, for runs over several nodes.

Every process builds the same operator (on its own CPU or GPU) and calls :func:`misfit` with
the same models and data. Process ``r`` of ``P`` solves the (model, frequency) pairs ``r, r +
P, ...``, and the values, gradients and data are summed over the group, so every process
returns the whole result. Start the processes with ``torchrun`` or Slurm's ``srun``, after
``torch.distributed.init_process_group`` (``"gloo"`` for CPUs, ``"nccl"`` for GPUs, each
process with its own GPU set by ``torch.cuda.set_device``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist


def _sum(x: np.ndarray, group) -> np.ndarray:
    """``x`` summed over ``group``, through this process's GPU when the group's backend is
    NCCL (which reduces only CUDA tensors)."""
    t = torch.from_numpy(np.ascontiguousarray(x))
    if t.is_complex():
        t = torch.view_as_real(t)
    if dist.get_backend(group) == "nccl":
        t = t.to(f"cuda:{torch.cuda.current_device()}")
    dist.all_reduce(t, group=group)
    out = t.cpu().numpy()
    return out.view(x.dtype).reshape(x.shape) if np.iscomplexobj(x) else out


def misfit(op, m, observed, sd, grad: bool = True, group=None):
    """:meth:`Helmholtz.misfit`, its (model, frequency) pairs split over ``group``'s
    processes; the same result on every process."""
    m = op._check(m)
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    tasks = op._tasks(m.shape[0])[rank::size]
    values, grads, data = op._misfit(m, observed, sd, grad, tasks)
    return (_sum(values, group), None if grads is None else _sum(grads, group),
            _sum(data, group))
