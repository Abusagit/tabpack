"""Runtime descriptor-driven GEMM for rectangular layers and Muon products."""

import triton
import triton.language as tl


@triton.jit
def dropout_scale(q, offsets, Seed):
    keep = q > 0
    if Seed is not None:
        seed = tl.load(Seed).to(tl.uint64)
        keep = keep & (tl.rand(seed, offsets.to(tl.uint32)) < q)
    scale = tl.where(keep, 1.0 / tl.where(q > 0, q, 1), 0)
    return keep, scale


@triton.jit
def store_mlp_output(
    Out, ReluMask, Keep, Seed, values, offsets, valid, column_start, RELU: tl.constexpr
):
    if RELU or Keep is not None:
        # Preserve the rounding of the separate linear output.
        values = values.to(Out.dtype.element_ty).to(tl.float32)
        if ReluMask is not None:
            tl.store(ReluMask + offsets, values > 0, valid)
        if RELU:
            values = tl.maximum(values, 0)
        if Keep is not None:
            keep, scale = dropout_scale(tl.load(Keep + column_start), offsets, Seed)
            values = tl.where(keep, values * scale, 0)
    tl.store(Out + offsets, values, valid)


@triton.jit
def grouped_dot(
    A,
    B,
    Bias,
    C,
    Descriptors,
    Tasks,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BIAS: tl.constexpr,
    Addend,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    ROUND_OUTPUT: tl.constexpr,
    ReluMask,
    Keep,
    Seed,
    RELU: tl.constexpr,
):
    task = tl.program_id(0)
    problem = tl.load(Tasks + task * 3)
    tile_m = tl.load(Tasks + task * 3 + 1)
    tile_n = tl.load(Tasks + task * 3 + 2)
    desc = Descriptors + problem * 13
    ao = tl.load(desc)
    bo = tl.load(desc + 1)
    co = tl.load(desc + 2)
    m = tl.load(desc + 3)
    n = tl.load(desc + 4)
    k = tl.load(desc + 5)
    am = tl.load(desc + 6)
    ak = tl.load(desc + 7)
    bk = tl.load(desc + 8)
    bn = tl.load(desc + 9)
    cm = tl.load(desc + 10)
    bias_offset = tl.load(desc + 12)
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(k, BK)):
        reduction = start * BK + kk
        a = tl.load(
            A + ao + rows[:, None] * am + reduction[None, :] * ak,
            (rows[:, None] < m) & (reduction[None, :] < k),
            0,
        )
        b = tl.load(
            B + bo + reduction[:, None] * bk + cols[None, :] * bn,
            (reduction[:, None] < k) & (cols[None, :] < n),
            0,
        )
        accumulator = tl.dot(a, b.to(a.dtype), accumulator)
    if BIAS:
        bias = tl.load(Bias + bias_offset + cols, cols < n, 0).to(tl.float32)
        accumulator += bias[None, :]
    offsets = co + rows[:, None] * cm + cols[None, :]
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    if ALPHA != 1.0:
        accumulator = accumulator * ALPHA
    if BETA != 0.0:
        accumulator += BETA * tl.load(Addend + offsets, valid, 0).to(tl.float32)
    if ROUND_OUTPUT:
        accumulator = accumulator.to(A.dtype.element_ty)
    store_mlp_output(C, ReluMask, Keep, Seed, accumulator, offsets, valid, co, RELU)
