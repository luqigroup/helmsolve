"""The torch layer of :class:`~helmsolve.Helmholtz2D`: complex data returned as ``(...,
2)`` real arrays, the backward pass by adjoint solves. When ``m`` requires a gradient the
forward pass keeps the wavefields, so the backward pass factors only ``A^H``."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class ForwardMap(torch.autograd.Function):
    """``m`` ``(B, Ne)`` to ``op``'s data ``(B, *data_shape, 2)``; differentiable once."""

    @staticmethod
    def forward(ctx, m, op):
        if m.dtype != torch.float64:
            raise ValueError(f"m must be float64; got {m.dtype}")
        mn = m.detach().cpu().numpy().copy()
        if m.requires_grad and op.keep_fields:
            d, ctx.fields = op.data(mn, fields=True)
        else:
            d, ctx.fields = op.data(mn), None
        ctx.op, ctx.m, ctx.device = op, mn, m.device
        return torch.stack([torch.from_numpy(d.real.copy()), torch.from_numpy(d.imag.copy())],
                           -1).to(m.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        g = grad.detach().cpu().numpy()
        out = ctx.op.vjp(ctx.m, g[..., 0] + 1j * g[..., 1], fields=ctx.fields)
        ctx.m = ctx.fields = None
        return torch.from_numpy(out).to(ctx.device), None


def apply(op, m: torch.Tensor) -> torch.Tensor:
    """``op``'s data for ``m`` ``(Ne,)`` or ``(B, Ne)``."""
    if m.dim() == 1:
        return ForwardMap.apply(m.unsqueeze(0), op)[0]
    return ForwardMap.apply(m, op)
