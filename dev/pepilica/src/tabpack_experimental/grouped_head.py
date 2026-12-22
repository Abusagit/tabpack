"""Grouped prediction head for compact activations and small output dimensions."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from tabpack_experimental.transfers import HEAD_BLOCK, TRANSFER_BLOCK


@triton.jit
def _predict(
    X,
    W,
    B,
    Y,
    Desc,
    Stride,
    MaxWidth,
    Outputs: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    member = tl.program_id(0)
    start = tl.load(Desc + 3 * member)
    batch = tl.load(Desc + 3 * member + 1)
    width = tl.load(Desc + 3 * member + 2)
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    out = tl.program_id(2)
    total = tl.full((BM,), 0, tl.float32)
    for tile in range(tl.cdiv(width, BK)):
        k = tile * BK + tl.arange(0, BK)
        x = tl.load(
            X + row[:, None] * Stride + start + k[None, :],
            (row[:, None] < batch) & (k[None, :] < width),
            0,
        )
        w = tl.load(W + (member * Outputs + out) * MaxWidth + k, k < width, 0)
        total += tl.sum(x.to(tl.float32) * w.to(x.dtype).to(tl.float32)[None, :], 1)
    bias = tl.load(B + member * Outputs + out).to(X.dtype.element_ty)
    tl.store(
        Y + (member * batch + row) * Outputs + out,
        total + bias.to(tl.float32),
        row < batch,
    )


@triton.jit
def _hidden_grad(
    DY, W, DX, Desc, Tasks, Stride, MaxWidth, Outputs: tl.constexpr, BLOCK: tl.constexpr
):
    task = tl.program_id(0) * 2
    member = tl.load(Tasks + task)
    offset = tl.load(Tasks + task + 1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(Desc + 3 * member)
    batch = tl.load(Desc + 3 * member + 1)
    width = tl.load(Desc + 3 * member + 2)
    row, k = offset // width, offset % width
    total = tl.full((BLOCK,), 0, tl.float32)
    for out in range(Outputs):
        dy = tl.load(DY + (member * batch + row) * Outputs + out, row < batch, 0)
        w = tl.load(W + (member * Outputs + out) * MaxWidth + k)
        total += dy.to(tl.float32) * w.to(dy.dtype).to(tl.float32)
    tl.store(DX + row * Stride + start + k, total, row < batch)


@triton.jit
def _head_grads(
    DY,
    X,
    DW,
    DB,
    Desc,
    Prefix,
    Members,
    SearchSteps: tl.constexpr,
    Stride,
    MaxWidth,
    Outputs: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Find the member whose half-open range contains this column tile.
    pid = tl.program_id(0)
    low, high = 0, Members
    for _ in tl.static_range(SearchSteps):
        mid = (low + high) // 2
        right = tl.load(Prefix + mid) <= pid
        low = tl.where(right, mid + 1, low)
        high = tl.where(right, high, mid)
    member = low - 1
    local_tile = pid - tl.load(Prefix + member)
    start = tl.load(Desc + 3 * member)
    batch = tl.load(Desc + 3 * member + 1)
    width = tl.load(Desc + 3 * member + 2)
    k = local_tile * BK + tl.arange(0, BK)
    out = tl.program_id(1)
    dw = tl.full((BK,), 0, tl.float32)
    db = tl.full((), 0, tl.float32)
    for tile in range(tl.cdiv(batch, BM)):
        row = tile * BM + tl.arange(0, BM)
        x = tl.load(
            X + row[:, None] * Stride + start + k[None, :],
            (row[:, None] < batch) & (k[None, :] < width),
            0,
        )
        dy = tl.load(DY + (member * batch + row) * Outputs + out, row < batch, 0).to(
            tl.float32
        )
        dw += tl.sum(x.to(tl.float32) * dy[:, None], 0)
        if local_tile == 0:
            db += tl.sum(dy, 0)
    tl.store(
        DW + (member * Outputs + out) * MaxWidth + k,
        dw.to(X.dtype.element_ty),
        k < width,
    )
    if local_tile == 0:
        tl.store(DB + member * Outputs + out, db.to(X.dtype.element_ty))


class GroupedHead(torch.autograd.Function):
    """Reuse the active layout descriptors. Only predictions have a model axis."""

    @staticmethod
    def forward(ctx, x, weight, bias, plan):
        n, outputs, width = weight.shape
        if (
            x.shape != plan.compact_shape
            or (n, x.size(0), width) != plan.padded_shape
            or x.dtype not in (torch.bfloat16, torch.float16)
            or bias.shape != (n, outputs)
            or any(
                not p.is_contiguous() or p.device != plan.descriptors.device
                for p in (x, weight, bias)
            )
        ):
            raise ValueError('Invalid compact head layout')
        y = x.new_empty((n, x.shape[0], outputs))
        _predict[(n, triton.cdiv(x.size(0), 16), outputs)](
            x, weight, bias, y, plan.descriptors, x.size(1), width, outputs, 16, 128
        )
        prefix, ctx.tiles = (
            plan.head_tiles if any(ctx.needs_input_grad[1:3]) else (None, 0)
        )
        ctx.save_for_backward(x, weight, plan.descriptors, plan.tasks, prefix)
        ctx.bias_dtype = bias.dtype
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, desc, tasks, prefix = ctx.saved_tensors
        dy = grad.contiguous()
        n, outputs, width = weight.shape
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            _hidden_grad[(len(tasks),)](
                dy, weight, dx, desc, tasks, x.size(1), width, outputs, TRANSFER_BLOCK
            )
        dw = db = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            # The head stays in the native optimizer and checkpoint formats.
            dw = torch.zeros_like(weight)
            db = weight.new_empty((n, outputs), dtype=ctx.bias_dtype)
            _head_grads[(ctx.tiles, outputs)](
                dy,
                x,
                dw,
                db,
                desc,
                prefix,
                n,
                n.bit_length(),
                x.size(1),
                width,
                outputs,
                64,
                HEAD_BLOCK,
            )
        return dx, dw, db, None
