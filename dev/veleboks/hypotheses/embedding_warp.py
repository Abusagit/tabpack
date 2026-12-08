"""Standalone FP32 cosine embeddings: audited warp layouts and autograd.

No optimizer experiment is installed here. make_variant(name) returns a callable
(x, weight, bias, affine_weight, affine_bias, d_embedding) -> [P,B,F,E].
Gluon variants specify layouts; ordinary Triton variants require TTGIR audit.
"""

import dataclasses
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
except ImportError:
    gluon = gl = None


@dataclasses.dataclass(frozen=True)
class Config:
    name: str
    rows: int = 4
    warps: int = 4
    channels: int = 32
    backward_batch: int = 32
    save_trig: int = 0  # 0=recompute, 31=compact E-1, 32=aligned E
    gluon: bool = False


COMPILED_KERNELS = {}


@triton.jit
def _forward_tl(
    X,
    W,
    BIAS,
    AW,
    AB,
    DIMS,
    Y,
    SAVE_C,
    SAVE_S,
    P: tl.constexpr,
    B: tl.constexpr,
    F: tl.constexpr,
    E: tl.constexpr,
    XSP: tl.constexpr,
    XSB: tl.constexpr,
    XSF: tl.constexpr,
    ROWS: tl.constexpr,
    CHANNELS: tl.constexpr,
    WARPS: tl.constexpr,
    SAVE: tl.constexpr,
    SAVE_E: tl.constexpr,
):
    r = tl.arange(0, ROWS)
    c = tl.arange(0, CHANNELS)
    total: tl.constexpr = P * B * F
    row = tl.program_id(0) * ROWS + r
    p = row // (B * F)
    batch = (row // F) % B
    feature = row % F
    x = tl.load(
        X + p * XSP + batch * XSB + feature * XSF, mask=row < total, other=0
    ).to(tl.float32)
    dimension = tl.load(DIMS + p, mask=row < total, other=E)
    frequency_offset = (p[:, None] * F + feature[:, None]) * (E - 1) + c[None, :] - 1
    frequency_mask = (row[:, None] < total) & (c[None, :] > 0) & (c[None, :] < E)
    weight = tl.load(W + frequency_offset, mask=frequency_mask, other=0).to(tl.float32)
    bias = tl.load(BIAS + frequency_offset, mask=frequency_mask, other=0).to(tl.float32)
    scaled_weight = weight * 6.283185307179586
    scaled_bias = bias * 6.283185307179586
    phase = libdevice.fma_rn(scaled_weight, x[:, None], scaled_bias)
    cosine = libdevice.cos(phase)
    z = tl.where(c[None, :] == 0, x[:, None], cosine)
    affine_offset = (p[:, None] * F + feature[:, None]) * E + c[None, :]
    affine_mask = (row[:, None] < total) & (c[None, :] < E)
    a = tl.load(AW + affine_offset, mask=affine_mask, other=0).to(tl.float32)
    b = tl.load(AB + affine_offset, mask=affine_mask, other=0).to(tl.float32)
    active = c[None, :] < dimension[:, None]
    a = a * active.to(tl.float32)
    b = b * active.to(tl.float32)
    result = libdevice.fma_rn(a, z, b)
    tl.store(Y + row[:, None] * E + c[None, :], result, mask=affine_mask)
    if SAVE:
        sine = libdevice.sin(phase)
        if SAVE_E == E:
            saved_offset = row[:, None] * E + c[None, :]
            saved_mask = affine_mask
        else:
            saved_offset = row[:, None] * (E - 1) + c[None, :] - 1
            saved_mask = frequency_mask
        tl.store(SAVE_C + saved_offset, cosine, mask=saved_mask)
        tl.store(SAVE_S + saved_offset, sine, mask=saved_mask)


if gluon is not None:

    @gluon.jit
    def _forward_gl(
        X,
        W,
        BIAS,
        AW,
        AB,
        DIMS,
        Y,
        SAVE_C,
        SAVE_S,
        P: gl.constexpr,
        B: gl.constexpr,
        F: gl.constexpr,
        E: gl.constexpr,
        XSP: gl.constexpr,
        XSB: gl.constexpr,
        XSF: gl.constexpr,
        ROWS: gl.constexpr,
        CHANNELS: gl.constexpr,
        WARPS: gl.constexpr,
        SAVE: gl.constexpr,
        SAVE_E: gl.constexpr,
    ):
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 32], [WARPS // (CHANNELS // 32), CHANNELS // 32], [1, 0]
        )
        r = gl.arange(0, ROWS, layout=gl.SliceLayout(1, layout))
        c = gl.arange(0, CHANNELS, layout=gl.SliceLayout(0, layout))
        total: gl.constexpr = P * B * F
        row = gl.program_id(0) * ROWS + r
        p = row // (B * F)
        batch = (row // F) % B
        feature = row % F
        x = gl.load(
            X + p * XSP + batch * XSB + feature * XSF, mask=row < total, other=0
        ).to(gl.float32)
        dimension = gl.load(DIMS + p, mask=row < total, other=E)
        frequency_offset = (
            (p[:, None] * F + feature[:, None]) * (E - 1) + c[None, :] - 1
        )
        frequency_mask = (row[:, None] < total) & (c[None, :] > 0) & (c[None, :] < E)
        weight = gl.load(W + frequency_offset, mask=frequency_mask, other=0).to(
            gl.float32
        )
        bias = gl.load(BIAS + frequency_offset, mask=frequency_mask, other=0).to(
            gl.float32
        )
        scaled_weight = weight * 6.283185307179586
        scaled_bias = bias * 6.283185307179586
        phase = libdevice.fma_rn(scaled_weight, x[:, None], scaled_bias)
        cosine = libdevice.cos(phase)
        z = gl.where(c[None, :] == 0, x[:, None], cosine)
        affine_offset = (p[:, None] * F + feature[:, None]) * E + c[None, :]
        affine_mask = (row[:, None] < total) & (c[None, :] < E)
        a = gl.load(AW + affine_offset, mask=affine_mask, other=0).to(gl.float32)
        b = gl.load(AB + affine_offset, mask=affine_mask, other=0).to(gl.float32)
        active = c[None, :] < dimension[:, None]
        a = a * active.to(gl.float32)
        b = b * active.to(gl.float32)
        result = libdevice.fma_rn(a, z, b)
        gl.store(Y + row[:, None] * E + c[None, :], result, mask=affine_mask)
        if SAVE:
            sine = libdevice.sin(phase)
            if SAVE_E == E:
                saved_offset = row[:, None] * E + c[None, :]
                saved_mask = affine_mask
            else:
                saved_offset = row[:, None] * (E - 1) + c[None, :] - 1
                saved_mask = frequency_mask
            gl.store(SAVE_C + saved_offset, cosine, mask=saved_mask)
            gl.store(SAVE_S + saved_offset, sine, mask=saved_mask)


@triton.jit
def _backward_tl(
    X,
    W,
    BIAS,
    AW,
    DIMS,
    DY,
    SAVE_C,
    SAVE_S,
    DX,
    PART_W,
    PART_B,
    PART_A,
    PART_AB,
    P: tl.constexpr,
    B: tl.constexpr,
    F: tl.constexpr,
    E: tl.constexpr,
    XSP: tl.constexpr,
    XSB: tl.constexpr,
    XSF: tl.constexpr,
    DYSP: tl.constexpr,
    DYSB: tl.constexpr,
    DYSF: tl.constexpr,
    DYSE: tl.constexpr,
    BT: tl.constexpr,
    CHANNELS: tl.constexpr,
    WARPS: tl.constexpr,
    CHUNKS: tl.constexpr,
    SAVE: tl.constexpr,
    SAVE_E: tl.constexpr,
    NEED_DX: tl.constexpr,
):
    r = tl.arange(0, BT)
    c = tl.arange(0, CHANNELS)
    feature = tl.program_id(0)
    chunk = tl.program_id(1)
    p = tl.program_id(2)
    batch = chunk * BT + r
    x = tl.load(X + p * XSP + batch * XSB + feature * XSF, mask=batch < B, other=0).to(
        tl.float32
    )
    dimension = tl.load(DIMS + p)
    foff = (p * F + feature) * (E - 1) + c - 1
    weight = tl.load(W + foff, mask=(c > 0) & (c < E), other=0).to(tl.float32)
    if SAVE:
        row = (p * B + batch[:, None]) * F + feature
        if SAVE_E == E:
            soff = row * E + c[None, :]
            smask = (batch[:, None] < B) & (c[None, :] < E)
        else:
            soff = row * (E - 1) + c[None, :] - 1
            smask = (batch[:, None] < B) & (c[None, :] > 0) & (c[None, :] < E)
        cosine = tl.load(SAVE_C + soff, mask=smask, other=0).to(tl.float32)
        sine = tl.load(SAVE_S + soff, mask=smask, other=0).to(tl.float32)
    else:
        bias = tl.load(BIAS + foff, mask=(c > 0) & (c < E), other=0).to(tl.float32)
        scaled_weight = weight * 6.283185307179586
        scaled_bias = bias * 6.283185307179586
        phase = libdevice.fma_rn(
            scaled_weight[None, :], x[:, None], scaled_bias[None, :]
        )
        cosine = libdevice.cos(phase)
        sine = libdevice.sin(phase)
    z = tl.where(c[None, :] == 0, x[:, None], cosine)
    aoff = (p * F + feature) * E + c
    a = tl.load(AW + aoff, mask=c < E, other=0).to(tl.float32)
    active = (c < E) & (c < dimension)
    go = tl.load(
        DY + p * DYSP + batch[:, None] * DYSB + feature * DYSF + c[None, :] * DYSE,
        mask=(batch[:, None] < B) & (c[None, :] < E),
        other=0,
    ).to(tl.float32)
    go = go * active[None, :].to(tl.float32)
    gcos = go * a[None, :]
    gphase = (-sine) * gcos
    gphase = tl.where(c[None, :] == 0, 0.0, gphase)
    if NEED_DX:
        scaled_weight = weight * 6.283185307179586
        gx = gphase * scaled_weight[None, :]
        gx = tl.where(c[None, :] == 0, gcos, gx)
        grad_x = tl.sum(gx, axis=1)
        tl.store(DX + (p * B + batch) * F + feature, grad_x, mask=batch < B)
    partial_w = tl.sum(gphase * x[:, None], axis=0)
    partial_b = tl.sum(gphase, axis=0)
    partial_a = tl.sum(go * z, axis=0)
    partial_ab = tl.sum(go, axis=0)
    fpartial = ((p * CHUNKS + chunk) * F + feature) * (E - 1) + c - 1
    apartial = ((p * CHUNKS + chunk) * F + feature) * E + c
    tl.store(PART_W + fpartial, partial_w, mask=(c > 0) & (c < E))
    tl.store(PART_B + fpartial, partial_b, mask=(c > 0) & (c < E))
    tl.store(PART_A + apartial, partial_a, mask=c < E)
    tl.store(PART_AB + apartial, partial_ab, mask=c < E)


if gluon is not None:

    @gluon.jit
    def _backward_gl(
        X,
        W,
        BIAS,
        AW,
        DIMS,
        DY,
        SAVE_C,
        SAVE_S,
        DX,
        PART_W,
        PART_B,
        PART_A,
        PART_AB,
        P: gl.constexpr,
        B: gl.constexpr,
        F: gl.constexpr,
        E: gl.constexpr,
        XSP: gl.constexpr,
        XSB: gl.constexpr,
        XSF: gl.constexpr,
        DYSP: gl.constexpr,
        DYSB: gl.constexpr,
        DYSF: gl.constexpr,
        DYSE: gl.constexpr,
        BT: gl.constexpr,
        CHANNELS: gl.constexpr,
        WARPS: gl.constexpr,
        CHUNKS: gl.constexpr,
        SAVE: gl.constexpr,
        SAVE_E: gl.constexpr,
        NEED_DX: gl.constexpr,
    ):
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 32], [WARPS // (CHANNELS // 32), CHANNELS // 32], [1, 0]
        )
        r = gl.arange(0, BT, layout=gl.SliceLayout(1, layout))
        c = gl.arange(0, CHANNELS, layout=gl.SliceLayout(0, layout))
        feature = gl.program_id(0)
        chunk = gl.program_id(1)
        p = gl.program_id(2)
        batch = chunk * BT + r
        x = gl.load(
            X + p * XSP + batch * XSB + feature * XSF, mask=batch < B, other=0
        ).to(gl.float32)
        dimension = gl.load(DIMS + p)
        foff = (p * F + feature) * (E - 1) + c - 1
        weight = gl.load(W + foff, mask=(c > 0) & (c < E), other=0).to(gl.float32)
        if SAVE:
            row = (p * B + batch[:, None]) * F + feature
            if SAVE_E == E:
                soff = row * E + c[None, :]
                smask = (batch[:, None] < B) & (c[None, :] < E)
            else:
                soff = row * (E - 1) + c[None, :] - 1
                smask = (batch[:, None] < B) & (c[None, :] > 0) & (c[None, :] < E)
            cosine = gl.load(SAVE_C + soff, mask=smask, other=0).to(gl.float32)
            sine = gl.load(SAVE_S + soff, mask=smask, other=0).to(gl.float32)
        else:
            bias = gl.load(BIAS + foff, mask=(c > 0) & (c < E), other=0).to(gl.float32)
            scaled_weight = weight * 6.283185307179586
            scaled_bias = bias * 6.283185307179586
            phase = libdevice.fma_rn(
                scaled_weight[None, :], x[:, None], scaled_bias[None, :]
            )
            cosine = libdevice.cos(phase)
            sine = libdevice.sin(phase)
        z = gl.where(c[None, :] == 0, x[:, None], cosine)
        aoff = (p * F + feature) * E + c
        a = gl.load(AW + aoff, mask=c < E, other=0).to(gl.float32)
        active = (c < E) & (c < dimension)
        go = gl.load(
            DY + p * DYSP + batch[:, None] * DYSB + feature * DYSF + c[None, :] * DYSE,
            mask=(batch[:, None] < B) & (c[None, :] < E),
            other=0,
        ).to(gl.float32)
        go = go * active[None, :].to(gl.float32)
        gcos = go * a[None, :]
        gphase = (-sine) * gcos
        gphase = gl.where(c[None, :] == 0, 0.0, gphase)
        if NEED_DX:
            scaled_weight = weight * 6.283185307179586
            gx = gphase * scaled_weight[None, :]
            gx = gl.where(c[None, :] == 0, gcos, gx)
            grad_x = gl.sum(gx, axis=1)
            gl.store(DX + (p * B + batch) * F + feature, grad_x, mask=batch < B)
        partial_w = gl.sum(gphase * x[:, None], axis=0)
        partial_b = gl.sum(gphase, axis=0)
        partial_a = gl.sum(go * z, axis=0)
        partial_ab = gl.sum(go, axis=0)
        fpartial = ((p * CHUNKS + chunk) * F + feature) * (E - 1) + c - 1
        apartial = ((p * CHUNKS + chunk) * F + feature) * E + c
        gl.store(PART_W + fpartial, partial_w, mask=(c > 0) & (c < E))
        gl.store(PART_B + fpartial, partial_b, mask=(c > 0) & (c < E))
        gl.store(PART_A + apartial, partial_a, mask=c < E)
        gl.store(PART_AB + apartial, partial_ab, mask=c < E)


@triton.jit
def _reduce_parameters(
    PART_W,
    PART_B,
    PART_A,
    PART_AB,
    DW,
    DB,
    DA,
    DAB,
    P: tl.constexpr,
    F: tl.constexpr,
    E: tl.constexpr,
    CHUNKS: tl.constexpr,
    CP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    chunks = tl.arange(0, CP)
    channel = index % E
    feature = (index // E) % F
    p = index // (F * E)
    apartial = (
        (p[None, :] * CHUNKS + chunks[:, None]) * F + feature[None, :]
    ) * E + channel[None, :]
    fpartial = (
        ((p[None, :] * CHUNKS + chunks[:, None]) * F + feature[None, :]) * (E - 1)
        + channel[None, :]
        - 1
    )
    amask = (index[None, :] < P * F * E) & (chunks[:, None] < CHUNKS)
    fmask = amask & (channel[None, :] > 0)
    ga = tl.sum(tl.load(PART_A + apartial, mask=amask, other=0), axis=0)
    gab = tl.sum(tl.load(PART_AB + apartial, mask=amask, other=0), axis=0)
    gw = tl.sum(tl.load(PART_W + fpartial, mask=fmask, other=0), axis=0)
    gb = tl.sum(tl.load(PART_B + fpartial, mask=fmask, other=0), axis=0)
    tl.store(DA + index, ga, mask=index < P * F * E)
    tl.store(DAB + index, gab, mask=index < P * F * E)
    frequency_index = (p * F + feature) * (E - 1) + channel - 1
    valid_frequency = (index < P * F * E) & (channel > 0)
    tl.store(DW + frequency_index, gw * 6.283185307179586, mask=valid_frequency)
    tl.store(DB + frequency_index, gb * 6.283185307179586, mask=valid_frequency)


def _configs():
    configs = [Config('tl_r4_e32_w4_bt32')]
    if gluon is not None:
        configs += [
            Config('gl_r4_e32_w4_bt32', gluon=True),
            Config('gl_r16_e32_w4_bt32', rows=16, gluon=True),
            Config('gl_r32_e32_w4_bt32', rows=32, gluon=True),
            Config('gl_r64_e32_w4_bt32', rows=64, gluon=True),
            Config('gl_r8_e32_w8_bt32', rows=8, warps=8, gluon=True),
            Config('gl_r2_e64_w4_bt32', rows=2, channels=64, gluon=True),
            Config('gl_r4_e32_w4_bt16', backward_batch=16, gluon=True),
            Config('gl_r4_e32_w4_bt64', backward_batch=64, gluon=True),
            Config('gl_r4_e32_w4_bt32_save_compact', save_trig=31, gluon=True),
            Config('gl_r4_e32_w4_bt32_save_aligned', save_trig=32, gluon=True),
        ]
    else:
        configs += [
            Config('tl_r16_e32_w4_bt32', rows=16),
            Config('tl_r2_e64_w4_bt32', rows=2, channels=64),
            Config('tl_r4_e32_w4_bt16', backward_batch=16),
            Config('tl_r4_e32_w4_bt64', backward_batch=64),
            Config('tl_r4_e32_w4_bt32_save_compact', save_trig=31),
            Config('tl_r4_e32_w4_bt32_save_aligned', save_trig=32),
        ]
    return {config.name: config for config in configs}


CANDIDATES = _configs()


def _record(config, stage, kernel, **details):
    COMPILED_KERNELS[(config.name, stage)] = {'kernel': kernel, **details}


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, affine_weight, affine_bias, dimensions, config):
        assert x.is_cuda and x.dtype == torch.float32 and x.ndim == 3
        assert all(
            t.dtype == torch.float32 and t.is_contiguous()
            for t in (weight, bias, affine_weight, affine_bias)
        )
        p, batch, features = x.shape
        e = affine_weight.shape[-1]
        if e > config.channels:
            raise ValueError(
                f'{config.name}: E={e} exceeds channel tile{config.channels}'
            )
        assert weight.shape == (p, features, e - 1)
        assert bias.shape == weight.shape
        assert affine_weight.shape == (p, features, e)
        assert affine_bias.shape == affine_weight.shape
        if dimensions is None:
            dimensions = torch.full((p,), e, device=x.device, dtype=torch.int64)
        assert dimensions.shape == (p,)
        output = torch.empty(
            (p, batch, features, e), device=x.device, dtype=torch.float32
        )
        save_e = e - 1 if config.save_trig == 31 else e
        if config.save_trig:
            cosine = torch.empty(
                (p, batch, features, save_e), device=x.device, dtype=torch.float32
            )
            sine = torch.empty_like(cosine)
        else:
            cosine = sine = torch.empty(0, device=x.device, dtype=torch.float32)
        kernel = _forward_gl if config.gluon else _forward_tl
        grid = (triton.cdiv(p * batch * features, config.rows),)
        compiled = kernel[grid](
            x,
            weight,
            bias,
            affine_weight,
            affine_bias,
            dimensions,
            output,
            cosine,
            sine,
            p,
            batch,
            features,
            e,
            *x.stride(),
            config.rows,
            config.channels,
            config.warps,
            bool(config.save_trig),
            save_e,
            num_warps=config.warps,
            enable_fp_fusion=False,
        )
        _record(
            config,
            'forward',
            compiled,
            grid=grid,
            input_strides=list(x.stride()),
            output_strides=list(output.stride()),
            parameter_frequency_strides=list(weight.stride()),
            saved_trig_strides=list(cosine.stride()) if config.save_trig else None,
        )
        ctx.save_for_backward(x, weight, bias, affine_weight, dimensions, cosine, sine)
        ctx.config = config
        ctx.e = e
        ctx.save_e = save_e
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, affine_weight, dimensions, cosine, sine = ctx.saved_tensors
        config = ctx.config
        p, batch, features = x.shape
        e = ctx.e
        chunks = triton.cdiv(batch, config.backward_batch)
        need_dx = ctx.needs_input_grad[0]
        dx = (
            torch.empty_like(x, memory_format=torch.contiguous_format)
            if need_dx
            else torch.empty(0, device=x.device, dtype=torch.float32)
        )
        dw = torch.empty_like(weight)
        db = torch.empty_like(bias)
        da = torch.empty_like(affine_weight)
        dab = torch.empty_like(affine_weight)
        pfw = torch.empty(
            (p, chunks, features, e - 1), device=x.device, dtype=torch.float32
        )
        pfb = torch.empty_like(pfw)
        pfa = torch.empty(
            (p, chunks, features, e), device=x.device, dtype=torch.float32
        )
        pfab = torch.empty_like(pfa)
        kernel = _backward_gl if config.gluon else _backward_tl
        grid = (features, chunks, p)
        compiled = kernel[grid](
            x,
            weight,
            bias,
            affine_weight,
            dimensions,
            grad_output,
            cosine,
            sine,
            dx,
            pfw,
            pfb,
            pfa,
            pfab,
            p,
            batch,
            features,
            e,
            *x.stride(),
            *grad_output.stride(),
            config.backward_batch,
            config.channels,
            config.warps,
            chunks,
            bool(config.save_trig),
            ctx.save_e,
            need_dx,
            num_warps=config.warps,
            enable_fp_fusion=False,
        )
        _record(
            config,
            'backward',
            compiled,
            grid=grid,
            need_dx=need_dx,
            grad_output_strides=list(grad_output.stride()),
        )
        reduction_grid = (triton.cdiv(p * features * e, 128),)
        compiled = _reduce_parameters[reduction_grid](
            pfw,
            pfb,
            pfa,
            pfab,
            dw,
            db,
            da,
            dab,
            p,
            features,
            e,
            chunks,
            triton.next_power_of_2(chunks),
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _record(config, 'parameter_reduction', compiled, grid=reduction_grid)
        values = (dx, dw, db, da, dab)
        grads = tuple(
            value if needed else None
            for value, needed in zip(values, ctx.needs_input_grad[:5])
        )
        return *grads, None, None


def make_variant(name):
    """Return six-tensor callable, suitable for the centrally captured fixture."""
    config = CANDIDATES[name]

    def apply(x, weight, bias, affine_weight, affine_bias, dimensions):
        return _Embedding.apply(
            x, weight, bias, affine_weight, affine_bias, dimensions, config
        )

    apply.config = config
    apply.__name__ = name
    return apply


def get_candidates():
    return {name: make_variant(name) for name in CANDIDATES}


def capabilities():
    return {
        'triton': triton.__version__,
        'gluon_available': gluon is not None,
        'libdevice_sincos_available': hasattr(libdevice, 'sincos'),
        'trig_implementation': 'FP32 libdevice.cos + libdevice.sin; no BF16 phase',
        'cuda_libdevice_3_8_source': 'https://github.com/triton-lang/triton/blob/release/3.8.x/'
        'third_party/nvidia/language/cuda/libdevice.py',
        'layout_claim': 'Gluon requests explicit blocked layouts; audit compiled TTGIR',
        'candidates': {
            name: dataclasses.asdict(config) for name, config in CANDIDATES.items()
        },
    }


def audit(name=None, directory=None):
    """Save compiled TTGIR/PTX and report actual encoding/register metadata."""
    result = {}
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
    for (candidate, stage), record in COMPILED_KERNELS.items():
        if name is not None and candidate != name:
            continue
        compiled = record['kernel']
        assembly = compiled.asm
        ttgir = assembly.get('ttgir', '')
        item = {key: value for key, value in record.items() if key != 'kernel'}
        item['requested'] = dataclasses.asdict(CANDIDATES[candidate])
        item['encoding_lines'] = [
            line
            for line in ttgir.splitlines()
            if 'blocked<' in line or 'threadsPerWarp' in line
        ]
        item['registers'] = getattr(compiled, 'n_regs', None)
        item['spills'] = getattr(compiled, 'n_spills', None)
        item['metadata'] = repr(compiled.metadata)
        if directory is not None:
            for ext in ('ttgir', 'ptx', 'llir'):
                if ext in assembly:
                    target = directory / f'{candidate}-{stage}.{ext}'
                    target.write_text(assembly[ext])
        result[f'{candidate}/{stage}'] = item
    return result


def install(name=None):
    """Install just the numerical embedding implementation, never H1 optimizer reuse."""
    from tabpackage import nn

    name = name or os.environ.get('TABPACK_EMBEDDING_VARIANT', 'gl_r4_e32_w4_bt32')
    if name not in CANDIDATES:
        raise ValueError(
            f'unknown embedding variant{name}; available{list(CANDIDATES)}'
        )
    apply = make_variant(name)
    original = nn.CosineEmbeddingsPack.forward

    def forward(self, x, pack_idx=None):
        if not x.is_cuda or pack_idx is not None:
            return original(self, x, pack_idx)
        return apply(
            x,
            self.weight,
            self.bias,
            self.elementwise_affine_weight,
            self.elementwise_affine_bias,
            self.d_embedding,
        )

    nn.CosineEmbeddingsPack.forward = forward
