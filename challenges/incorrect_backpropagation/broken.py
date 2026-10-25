"""Broken custom autograd LinearFunction with incorrect backward gradients."""

import torch


class BrokenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        ctx.save_for_backward(x, weight, bias)
        out = x.matmul(weight.t())
        if bias is not None:
            out = out + bias
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_output.matmul(weight)
        # Bug: wrong sign / missing proper transpose alignment on grad_weight and wrong axis on bias
        grad_weight = x.t().matmul(grad_output).t() * 0.5
        grad_bias = grad_output.mean(dim=0) if bias is not None else None
        return grad_x, grad_weight, grad_bias


def custom_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return BrokenLinearFn.apply(x, weight, bias)
