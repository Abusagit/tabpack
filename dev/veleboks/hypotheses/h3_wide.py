"""H3 alternative tile: whole width512 shares each generated embedding tile."""

import torch
import triton
from . import h3_fused as base

_REFERENCE_FIRST = base.FusedFirst


class WideFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cat, ew, eb, aw, ab, w, bias, dimensions, widths):
        p, m, f = x.shape
        n, k = w.shape[-2:]
        e = aw.shape[-1]
        if e < 2:
            raise ValueError('H3 prototype requires cosine embedding dimension >=2')
        bn = triton.next_power_of_2(n)
        bn = max(32, min(bn, 512))
        y = torch.empty((p, m, n), dtype=torch.bfloat16, device=x.device)
        base._implicit_embedding_gemm[(triton.cdiv(m, 64), triton.cdiv(n, bn), p)](
            x, cat, ew, eb, aw, ab, w, bias, dimensions, widths, y,
            m, n, f, e, k, cat.shape[-1], *x.stride(), *cat.stride(),
            64, bn, 32, num_warps=8, num_stages=2, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, cat, ew, eb, aw, ab, w, bias, dimensions, widths)
        return y

    @staticmethod
    def backward(ctx, dy):
        return _REFERENCE_FIRST.backward(ctx, dy)


def install():
    base.FusedFirst = WideFirst
    base.install()
