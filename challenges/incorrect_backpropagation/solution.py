"""Reference custom autograd LinearFunction with exact analytical gradients."""

import torch


class FixedLinearFn(torch.autograd.Function):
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
        x_2d = x.reshape(-1, x.shape[-1])
        g_2d = grad_output.reshape(-1, grad_output.shape[-1])
        grad_x = g_2d.matmul(weight).reshape(x.shape) if ctx.needs_input_grad[0] else None
        grad_weight = g_2d.t().matmul(x_2d) if ctx.needs_input_grad[1] else None
        grad_bias = g_2d.sum(dim=0) if (bias is not None and ctx.needs_input_grad[2]) else None
        return grad_x, grad_weight, grad_bias


def custom_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return FixedLinearFn.apply(x, weight, bias)
