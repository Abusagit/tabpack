"""Cosine features written directly to the grouped input's active columns."""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from tabpack_experimental.fixed_slot_matrix import BACKWARD_COLUMNS


@triton.jit
def _cosine_columns(
    X,
    Cat,
    W,
    B,
    Scale,
    Shift,
    Members,
    Columns,
    TileIds,
    Y,
    DY,
    DX,
    DW,
    DB,
    DS,
    DT,
    S0,
    S1,
    S2,
    C0,
    C1,
    C2,
    Batch,
    Width,
    F: tl.constexpr,
    E: tl.constexpr,
    TAU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # The first channel of each feature is its original value. Only the
    # remaining E-1 channels have frequency and phase parameters.
    tile_id = tl.program_id(0)
    if TileIds is not None:
        tile_id = tl.load(TileIds + tile_id)
    col = tile_id * BN + tl.arange(0, BN)
    valid = col < Width
    member = tl.load(Members + col, valid, 0)
    native = tl.load(Columns + col, valid, 0)
    feature, channel = native // E, native % E
    numerical = valid & (native < F * E)
    cosine = numerical & (channel != 0)
    idx = (member * F + feature) * (E - 1) + channel - 1
    affine = member * (F * E) + native
    w = tl.load(W + idx, cosine, 0) * TAU
    b = tl.load(B + idx, cosine, 0) * TAU
    scale = tl.load(Scale + affine, numerical, 0)
    if DY is None:
        shift = tl.load(Shift + affine, numerical, 0)
        tiles = 1
    else:
        dw = tl.full((BN,), 0, tl.float32)
        db = tl.full((BN,), 0, tl.float32)
        ds = tl.full((BN,), 0, tl.float32)
        dt = tl.full((BN,), 0, tl.float32)
        tiles = tl.cdiv(Batch, BM)
    for tile in range(tiles):
        row = (tl.program_id(1) + tile) * BM + tl.arange(0, BM)
        inside = (row[:, None] < Batch) & numerical[None, :]
        x = tl.load(
            X + member[None, :] * S0 + row[:, None] * S1 + feature[None, :] * S2,
            inside,
            0,
        )
        angle = b[None, :] + w[None, :] * x
        value = tl.where(cosine[None, :], tl.cos(angle), x)
        offset = row[:, None] * Width + col[None, :]
        if DY is None:
            out = shift[None, :] + scale[None, :] * value
            if Cat is not None:
                cat = tl.load(
                    Cat
                    + member[None, :] * C0
                    + row[:, None] * C1
                    + (native[None, :] - F * E) * C2,
                    (row[:, None] < Batch) & valid[None, :] & ~numerical[None, :],
                    0,
                )
                out = tl.where(numerical[None, :], out, cat)
            tl.store(Y + offset, out, (row[:, None] < Batch) & valid[None, :])
        else:
            dy = tl.load(DY + offset, inside, 0).to(tl.float32)
            dv = dy * scale[None, :]
            da = -tl.sin(angle) * dv
            dw += tl.sum(da * x, 0)
            db += tl.sum(da, 0)
            ds += tl.sum(dy * value, 0)
            dt += tl.sum(dy, 0)
            if DX is not None:
                dx = tl.where(cosine[None, :], da * w[None, :], dv)
                tl.atomic_add(
                    DX
                    + (member[None, :] * Batch + row[:, None]) * F
                    + feature[None, :],
                    dx,
                    inside,
                    sem='relaxed',
                )
    if DY is not None:
        tl.store(DW + idx, dw * TAU, cosine)
        tl.store(DB + idx, db * TAU, cosine)
        tl.store(DS + affine, ds, numerical)
        tl.store(DT + affine, dt, numerical)


class CompactCosine(torch.autograd.Function):
    """Recompute phases in backward instead of saving padded activations."""

    @staticmethod
    def forward(ctx, x, cat, weight, bias, scale, shift, plan, dtype):
        n, batch, features = x.shape
        embedding = scale.size(-1)
        params = (weight, bias, scale, shift)
        if (
            n != len(plan.active)
            or plan.numerical_width not in (None, features * embedding)
            or weight.shape != (n, features, embedding - 1)
            or bias.shape != weight.shape
            or scale.shape != (n, features, embedding)
            or shift.shape != scale.shape
            or x.dtype != torch.float32
            or dtype not in (torch.float16, torch.bfloat16)
            or x.device != plan.members.device
            or any(
                p.dtype != torch.float32
                or p.device != x.device
                or not p.is_contiguous()
                for p in params
            )
            or (
                cat is not None
                and (cat.shape[:2] != x.shape[:2] or cat.device != x.device)
            )
            or plan.max_column
            >= features * scale.size(-1) + (0 if cat is None else cat.size(-1))
        ):
            raise ValueError('Invalid compact cosine input or column map')
        y = x.new_empty((batch, plan.width), dtype=dtype)
        ctx.save_for_backward(
            x, *params, plan.members, plan.columns, plan.numerical_tiles
        )
        if batch:
            _cosine_columns[(triton.cdiv(plan.width, 64), triton.cdiv(batch, 16))](
                x,
                cat,
                *params,
                plan.members,
                plan.columns,
                None,
                y,
                None,
                None,
                None,
                None,
                None,
                None,
                *x.stride(),
                *(cat.stride() if cat is not None else (0, 0, 0)),
                batch,
                plan.width,
                features,
                scale.size(-1),
                math.tau,
                16,
                64,
                enable_fp_fusion=True,
            )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight, bias, scale, shift, members, columns, tiles = ctx.saved_tensors
        dx = x.new_zeros(x.shape) if ctx.needs_input_grad[0] else None
        # Only the small native parameter gradients have unused channels.
        grads = [torch.zeros_like(p) for p in (weight, bias, scale, shift)]
        batch, width = dy.shape
        n_tiles = triton.cdiv(width, BACKWARD_COLUMNS) if tiles is None else len(tiles)
        if batch and n_tiles:
            _cosine_columns[(n_tiles, 1)](
                x,
                None,
                weight,
                bias,
                scale,
                None,
                members,
                columns,
                tiles,
                None,
                dy.contiguous(),
                dx,
                *grads,
                *x.stride(),
                0,
                0,
                0,
                batch,
                width,
                x.shape[-1],
                scale.size(-1),
                math.tau,
                64,
                BACKWARD_COLUMNS,
                enable_fp_fusion=True,
            )
        return dx, None, *grads, None, None
