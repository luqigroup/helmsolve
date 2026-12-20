"""The torch layer of :class:`~helmsolve.Helmholtz`: complex data returned as ``(...,
2)`` real arrays in the model's dtype (float32 or float64, whatever the operator's
precision), the backward pass by adjoint solves. When ``m`` requires a gradient and the
operator keeps fields, the forward pass keeps the wavefields, so the backward pass solves
only the adjoint."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class ForwardMap(torch.autograd.Function):
    """``m`` ``(B, Ne)`` to ``op``'s data ``(B, *data_shape, 2)``; differentiable once."""

    @staticmethod
    def forward(ctx, m, op):
        if m.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"m must be float32 or float64; got {m.dtype}")
        mn = m.detach().cpu().double().numpy()
        if m.requires_grad and op.keep_fields:
            d, ctx.fields = op.data(mn, fields=True)
        else:
            d, ctx.fields = op.data(mn), None
        ctx.op, ctx.m = op, mn
        return torch.stack([torch.from_numpy(d.real.copy()), torch.from_numpy(d.imag.copy())],
                           -1).to(m.device, m.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        g = grad.detach().cpu().double().numpy()
        out = ctx.op.vjp(ctx.m, g[..., 0] + 1j * g[..., 1], fields=ctx.fields)
        ctx.m = ctx.fields = None
        return torch.from_numpy(out).to(grad.device, grad.dtype), None


def apply(op, m: torch.Tensor) -> torch.Tensor:
    """``op``'s data for ``m`` ``(Ne,)`` or ``(B, Ne)``."""
    if m.dim() == 1:
        return ForwardMap.apply(m.unsqueeze(0), op)[0]
    return ForwardMap.apply(m, op)
