"""Offset and leading dimension tables for compact row-major matrix packs."""

from itertools import accumulate
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .utils import _locate_matrix

ALIGNMENT = 8
COPY_BLOCK = 512


class MatrixLayout:
    def __init__(self, shapes, device, *, alignment=ALIGNMENT):
        self.shapes = tuple(shapes)
        self.alignment = alignment
        self.count = len(shapes)
        self.strides = tuple(
            triton.cdiv(cols, alignment) * alignment for _, cols in shapes
        )
        sizes = [rows * stride for (rows, _), stride in zip(shapes, self.strides)]
        self.offsets = tuple(accumulate(sizes, initial=0))
        self.numel = self.offsets[-1]
        self.max_size = max(sizes, default=0)
        self.device = device
        self.table = torch.tensor(
            [
                (*shape, stride, offset)
                for shape, stride, offset in zip(
                    self.shapes, self.strides, self.offsets
                )
            ],
            device=device,
            dtype=torch.int64,
        ).reshape(-1, 4)
        self.prefix = self.make_prefix(triton.cdiv(size, COPY_BLOCK) for size in sizes)

    def matrix(self, data, i):
        rows, cols = self.shapes[i]
        start, end = self.offsets[i : i + 2]
        return data[start:end].view(rows, self.strides[i])[:, :cols]

    def gather(self, data, indices):
        return (
            torch.cat([data[self.offsets[i] : self.offsets[i + 1]] for i in indices])
            if indices
            else data.new_empty(0)
        )

    def with_device(self, device):
        return (
            self
            if device == self.device
            else MatrixLayout(self.shapes, device, alignment=self.alignment)
        )

    def make_prefix(self, counts):
        values = list(accumulate(counts, initial=0))
        return torch.tensor(values, device=self.device, dtype=torch.int32), values[-1]

    def select(self, indices):
        return self.table.index_select(0, indices)

    @property
    def grid(self):
        return (triton.cdiv(self.max_size, COPY_BLOCK), self.count)


@triton.jit
def matrix_fields(table, matrix, ALIGNED: tl.constexpr = True):
    ptr = table + matrix * 4
    stride = tl.load(ptr + 2).to(tl.int32)
    if ALIGNED:
        stride = tl.multiple_of(stride, 8)
    return (
        tl.load(ptr).to(tl.int32),
        tl.load(ptr + 1).to(tl.int32),
        stride,
        tl.load(ptr + 3),
    )


@triton.jit
def _copy(
    dense,
    compact,
    table,
    prefix,
    count,
    s0,
    s1,
    s2,
    PACK: tl.constexpr,
    ALIGNED: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, SEARCH_STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, cols, stride, offset = matrix_fields(table, model, ALIGNED)
    r, c = local // stride, local % stride
    valid = (r < rows) & (c < cols)
    dense_ptr = dense + model * s0 + r * s1 + c * s2
    if PACK:
        value = tl.load(dense_ptr, valid, 0)
        tl.store(compact + offset + local, value, r < rows)
    else:
        value = tl.load(compact + offset + local, valid, 0)
        tl.store(dense_ptr, value, valid)


def pack_from_dense(dense, layout, dtype=None):
    compact = torch.empty(layout.numel, dtype=dtype or dense.dtype, device=dense.device)
    prefix, tiles = layout.prefix
    if tiles:
        _copy[(tiles,)](
            dense,
            compact,
            layout.table,
            prefix,
            layout.count,
            *dense.stride(),
            PACK=True,
            ALIGNED=layout.alignment == ALIGNMENT,
            SEARCH_STEPS=layout.count.bit_length(),
            BLOCK=COPY_BLOCK,
        )
    return compact


def unpack_to_dense(compact, layout, shape, dtype=None):
    dense = torch.zeros(shape, dtype=dtype or compact.dtype, device=compact.device)
    prefix, tiles = layout.prefix
    if tiles:
        _copy[(tiles,)](
            dense,
            compact,
            layout.table,
            prefix,
            layout.count,
            *dense.stride(),
            PACK=False,
            ALIGNED=layout.alignment == ALIGNMENT,
            SEARCH_STEPS=layout.count.bit_length(),
            BLOCK=COPY_BLOCK,
        )
    return dense


class PackData(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dense, layout, dtype):
        ctx.layout, ctx.shape, ctx.dtype = layout, dense.shape, dense.dtype
        return pack_from_dense(dense, layout, dtype)

    @staticmethod
    def backward(ctx, grad):
        return unpack_to_dense(grad, ctx.layout, ctx.shape, ctx.dtype), None, None


class UnpackData(torch.autograd.Function):
    @staticmethod
    def forward(ctx, compact, layout, shape):
        ctx.layout = layout
        return unpack_to_dense(compact, layout, shape)

    @staticmethod
    def backward(ctx, grad):
        return pack_from_dense(grad, ctx.layout), None, None


class CompactActivation(NamedTuple):
    data: torch.Tensor
    layout: MatrixLayout
    shape: tuple

    def dense(self):
        return UnpackData.apply(self.data, self.layout, self.shape)


@triton.jit
def _bias_sum(
    grad, bias, out_layout, bias_layout, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr
):
    model = tl.program_id(1)
    rows, cols, stride, offset = matrix_fields(out_layout, model)
    _, _, _, bias_offset = matrix_fields(bias_layout, model)
    c = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_R, BLOCK_C), tl.float32)
    for i in range(tl.cdiv(rows, BLOCK_R)):
        row = i * BLOCK_R + r
        acc += tl.load(
            grad + offset + row[:, None] * stride + c[None, :],
            (row[:, None] < rows) & (c[None, :] < cols),
            0,
        ).to(tl.float32)
    tl.store(bias + bias_offset + c, tl.sum(acc, axis=0), c < cols)


def sum_bias(grad, out_layout, bias_table, bias_size):
    bias = grad.new_zeros(bias_size)
    if out_layout.count:
        _bias_sum[
            (triton.cdiv(max(c for _, c in out_layout.shapes), 32), out_layout.count)
        ](
            grad,
            bias,
            out_layout.table,
            bias_table,
            BLOCK_R=32,
            BLOCK_C=32,
        )
    return bias


@triton.jit
def _transfer(
    src,
    dst,
    table,
    full_table,
    prefix,
    count,
    SCATTER: tl.constexpr,
    ZERO: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, _, stride, packed_offset = matrix_fields(table, model)
    _, _, _, full_offset = matrix_fields(full_table, model)
    read_offset, write_offset = (
        (packed_offset, full_offset) if SCATTER else (full_offset, packed_offset)
    )
    live = local < rows * stride
    value = 0 if ZERO else tl.load(src + read_offset + local, live, 0)
    tl.store(dst + write_offset + local, value, live)


class MergeData(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, src, layout, full_table):
        result = base.clone()
        ctx.layout, ctx.full_table = layout, full_table
        prefix, tiles = layout.prefix
        _transfer[(tiles,)](
            src,
            result,
            layout.table,
            full_table,
            prefix,
            layout.count,
            True,
            False,
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        return result

    @staticmethod
    def backward(ctx, grad):
        layout = ctx.layout
        prefix, tiles = layout.prefix
        base_grad = grad.clone()
        src_grad = grad.new_empty(layout.numel)
        _transfer[(tiles,)](
            grad,
            src_grad,
            layout.table,
            ctx.full_table,
            prefix,
            layout.count,
            False,
            False,
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        _transfer[(tiles,)](
            None,
            base_grad,
            layout.table,
            ctx.full_table,
            prefix,
            layout.count,
            True,
            True,
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        return base_grad, src_grad, None, None


@triton.jit
def _dropout(
    data,
    output,
    seed,
    p,
    table,
    prefix,
    count,
    VECTOR: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, _, stride, offset = matrix_fields(table, model)
    x = tl.load(data + offset + local, local < rows * stride, 0)
    p_drop = tl.load(p + model) if VECTOR else p
    keep = (
        tl.rand(tl.load(seed).to(tl.uint32), (offset + local).to(tl.uint32)) >= p_drop
    )
    result = x * (keep.to(tl.float32) / (1 - p_drop)).to(x.dtype)
    tl.store(output + offset + local, result, local < rows * stride)


class DropoutData(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, p, layout):
        ctx.layout, ctx.p = layout, p
        seed = torch.randint(0, 2**32, (), device=data.device, dtype=torch.int64)
        ctx.save_for_backward(seed)
        return DropoutData._apply_mask(data, p, layout, seed)

    @staticmethod
    def backward(ctx, grad):
        (seed,) = ctx.saved_tensors
        return DropoutData._apply_mask(grad, ctx.p, ctx.layout, seed), None, None

    @staticmethod
    def _apply_mask(data, p, layout, seed):
        output = torch.empty_like(data)
        prefix, tiles = layout.prefix
        _dropout[(tiles,)](
            data,
            output,
            seed,
            p,
            layout.table,
            prefix,
            layout.count,
            isinstance(p, torch.Tensor),
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        return output
