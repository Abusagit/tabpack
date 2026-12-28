"""Opt-in actual-dimension fused cosine embeddings/first Linear experiment.

The kernels preserve padded FP32 parameters and group
members by embedding dimension and mask padded output rows. dW is zero-initialized in
master layout, then active compact columns are scattered. No full embeddings or
full dEmbeddings are materialized. Group metadata is cached by buffer identity and
version.
"""

from collections import OrderedDict

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_CACHE = OrderedDict()
_SUPPORTED = {4, 8, 16, 32, 48, 64}


def _plan(inputs):
    dims, widths = inputs[8:]
    key = (
        id(dims),
        dims._version,
        id(widths),
        widths._version,
        tuple(inputs[6].shape),
        str(inputs[0].device),
    )
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key][2]
    ds, ns = dims.tolist(), widths.tolist()
    emax = inputs[4].shape[-1]
    supported = all(
        d in _SUPPORTED and d <= emax and (d != 48 or emax == 64) for d in ds
    )
    groups = OrderedDict()
    dim_groups = OrderedDict()
    if supported:
        for p, pair in enumerate(zip(ds, ns)):
            groups.setdefault(pair, []).append(p)
            dim_groups.setdefault(pair[0], []).append(p)
    supported = supported and all(
        n <= inputs[6].shape[1] and n in {64, 128, 256, 384, 512, 768, 1024} for n in ns
    )
    result = {
        'supported': supported,
        'dimensions': ds,
        'widths': ns,
        'dimension_groups': [
            (d, torch.tensor(members, dtype=torch.int32, device=dims.device))
            for d, members in dim_groups.items()
        ],
        'groups': [
            (d, n, torch.tensor(members, dtype=torch.int32, device=dims.device))
            for (d, n), members in groups.items()
        ],
    }
    _CACHE[key] = (dims, widths, result)
    while len(_CACHE) > 64:
        _CACHE.popitem(last=False)
    return result


@triton.jit
def _forward_tile(
    X,
    C,
    EW,
    EB,
    AW,
    AB,
    W,
    BIAS,
    P,
    MID,
    NID,
    WIDTH,
    M: tl.constexpr,
    NMAX: tl.constexpr,
    F: tl.constexpr,
    EMAX: tl.constexpr,
    K: tl.constexpr,
    NC: tl.constexpr,
    D: tl.constexpr,
    XPS: tl.constexpr,
    XMS: tl.constexpr,
    XFS: tl.constexpr,
    CPS: tl.constexpr,
    CMS: tl.constexpr,
    CCS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = MID * BM + tl.arange(0, BM)
    n = NID * BN + tl.arange(0, BN)
    # A 48-channel member uses a masked 64-channel tile.
    DT: tl.constexpr = 64 if D == 48 else D
    rf = tl.arange(0, BK // DT)
    c = tl.arange(0, DT)
    acc = tl.zeros((BM, BN), tl.float32)
    for group in range(tl.cdiv(F, BK // DT)):
        f = group * (BK // DT) + rf
        x = tl.load(
            X + P * XPS + m[:, None] * XMS + f[None, :] * XFS,
            (m[:, None] < M) & (f[None, :] < F),
            other=0,
        )
        ew = (
            tl.load(
                EW + P * F * (EMAX - 1) + f[:, None] * (EMAX - 1) + c[None, :] - 1,
                (f[:, None] < F) & (c[None, :] > 0),
                other=0,
            )
            * 6.283185307179586
        )
        eb = (
            tl.load(
                EB + P * F * (EMAX - 1) + f[:, None] * (EMAX - 1) + c[None, :] - 1,
                (f[:, None] < F) & (c[None, :] > 0),
                other=0,
            )
            * 6.283185307179586
        )
        original = f[:, None] * EMAX + c[None, :]
        aw = tl.load(AW + P * F * EMAX + original, f[:, None] < F, other=0)
        ab = tl.load(AB + P * F * EMAX + original, f[:, None] < F, other=0)
        theta = tl.fma(x[:, :, None], ew[None, :, :], eb[None, :, :])
        embedding = tl.where(c[None, None, :] == 0, x[:, :, None], libdevice.cos(theta))
        value = tl.fma(aw[None, :, :], embedding, ab[None, :, :])
        value = tl.where((m[:, None, None] < M) & (f[None, :, None] < F), value, 0.0)
        if D == 48:
            value = tl.where(c[None, None, :] < D, value, 0.0)
        value = tl.reshape(value, (BM, BK)).to(tl.bfloat16)
        k = tl.reshape(original, (BK,))
        w = tl.load(
            W + P * NMAX * K + n[:, None] * K + k[None, :],
            (n[:, None] < WIDTH) & ((k[None, :] // EMAX) < F),
            other=0,
        ).to(tl.bfloat16)
        acc = tl.dot(value, tl.trans(w), acc)
    for group in range(tl.cdiv(NC, BK)):
        ccat = group * BK + tl.arange(0, BK)
        value = tl.load(
            C + P * CPS + m[:, None] * CMS + ccat[None, :] * CCS,
            (m[:, None] < M) & (ccat[None, :] < NC),
            other=0,
        ).to(tl.bfloat16)
        w = tl.load(
            W + P * NMAX * K + n[:, None] * K + (F * EMAX + ccat[None, :]),
            (n[:, None] < WIDTH) & (ccat[None, :] < NC),
            other=0,
        ).to(tl.bfloat16)
        acc = tl.dot(value, tl.trans(w), acc)
    bias = (
        tl.load(BIAS + P * NMAX + n, n < WIDTH, other=0).to(tl.bfloat16).to(tl.float32)
    )
    return (acc + bias[None, :]).to(tl.bfloat16)


@triton.jit
def _forward(
    X,
    C,
    EW,
    EB,
    AW,
    AB,
    W,
    BIAS,
    MEMBERS,
    WIDTH,
    Y,
    M: tl.constexpr,
    NMAX: tl.constexpr,
    F: tl.constexpr,
    EMAX: tl.constexpr,
    K: tl.constexpr,
    NC: tl.constexpr,
    D: tl.constexpr,
    XPS: tl.constexpr,
    XMS: tl.constexpr,
    XFS: tl.constexpr,
    CPS: tl.constexpr,
    CMS: tl.constexpr,
    CCS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.load(MEMBERS + tl.program_id(2))
    mid = tl.program_id(0)
    nid = tl.program_id(1)
    width = tl.load(WIDTH + p)
    value = tl.zeros((BM, BN), tl.bfloat16)
    if nid * BN < width:
        value = _forward_tile(
            X,
            C,
            EW,
            EB,
            AW,
            AB,
            W,
            BIAS,
            p,
            mid,
            nid,
            width,
            M,
            NMAX,
            F,
            EMAX,
            K,
            NC,
            D,
            XPS,
            XMS,
            XFS,
            CPS,
            CMS,
            CCS,
            BM,
            BN,
            BK,
        )
    m = mid * BM + tl.arange(0, BM)
    n = nid * BN + tl.arange(0, BN)
    value = tl.where(n[None, :] < width, value, 0.0)
    tl.store(
        Y + p * M * NMAX + m[:, None] * NMAX + n[None, :],
        value,
        (m[:, None] < M) & (n[None, :] < NMAX),
    )


@triton.jit
def _dw(
    X,
    C,
    EW,
    EB,
    AW,
    AB,
    DY,
    MEMBERS,
    DW,
    M: tl.constexpr,
    NMAX: tl.constexpr,
    F: tl.constexpr,
    EMAX: tl.constexpr,
    K: tl.constexpr,
    NC: tl.constexpr,
    D: tl.constexpr,
    NI: tl.constexpr,
    XPS: tl.constexpr,
    XMS: tl.constexpr,
    XFS: tl.constexpr,
    CPS: tl.constexpr,
    CMS: tl.constexpr,
    CCS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    p = tl.load(MEMBERS + tl.program_id(2))
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    compact = tl.program_id(1) * BK + tl.arange(0, BK)
    numeric = compact < F * D
    f = compact // D
    c = compact % D
    original = tl.where(numeric, f * EMAX + c, F * EMAX + compact - F * D)
    r = tl.arange(0, BR)
    ew = (
        tl.load(
            EW + p * F * (EMAX - 1) + f * (EMAX - 1) + c - 1, numeric & (c > 0), other=0
        )
        * 6.283185307179586
    )
    eb = (
        tl.load(
            EB + p * F * (EMAX - 1) + f * (EMAX - 1) + c - 1, numeric & (c > 0), other=0
        )
        * 6.283185307179586
    )
    aw = tl.load(AW + p * F * EMAX + original, numeric, other=0)
    ab = tl.load(AB + p * F * EMAX + original, numeric, other=0)
    acc = tl.zeros((BN, BK), tl.float32)
    for group in range(tl.cdiv(M, BR)):
        m = group * BR + r
        x = tl.load(
            X + p * XPS + m[:, None] * XMS + f[None, :] * XFS,
            (m[:, None] < M) & numeric[None, :],
            other=0,
        )
        theta = tl.fma(x, ew[None, :], eb[None, :])
        emb = tl.where(c[None, :] == 0, x, libdevice.cos(theta))
        val = tl.fma(aw[None, :], emb, ab[None, :])
        if NC > 0:
            cat = tl.load(
                C + p * CPS + m[:, None] * CMS + (compact[None, :] - F * D) * CCS,
                (m[:, None] < M) & ~numeric[None, :] & (compact[None, :] < F * D + NC),
                other=0,
            )
            val = tl.where(numeric[None, :], val, cat)
        val = tl.where((m[:, None] < M) & (compact[None, :] < F * D + NC), val, 0.0).to(
            tl.bfloat16
        )
        dy = tl.load(
            DY + p * M * NMAX + m[None, :] * NMAX + n[:, None],
            (m[None, :] < M) & (n[:, None] < NI),
            other=0,
        ).to(tl.bfloat16)
        acc = tl.dot(dy, val, acc)
    tl.store(
        DW + p * NMAX * K + n[:, None] * K + original[None, :],
        acc.to(tl.bfloat16).to(tl.float32),
        (n[:, None] < NI) & (compact[None, :] < F * D + NC),
    )


@triton.jit
def _dx(
    X,
    EW,
    EB,
    AW,
    W,
    DY,
    MEMBERS,
    DX,
    PAW,
    PAB,
    PEW,
    PEB,
    M: tl.constexpr,
    NMAX: tl.constexpr,
    F: tl.constexpr,
    EMAX: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    NI: tl.constexpr,
    CHUNKS: tl.constexpr,
    XPS: tl.constexpr,
    XMS: tl.constexpr,
    XFS: tl.constexpr,
    BM: tl.constexpr,
    BE: tl.constexpr,
    BN: tl.constexpr,
):
    p = tl.load(MEMBERS + tl.program_id(2))
    chunk = tl.program_id(1)
    DT: tl.constexpr = 64 if D == 48 else D
    f = tl.program_id(0) * (BE // DT) + tl.arange(0, BE // DT)
    c = tl.arange(0, DT)
    m = chunk * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    original = tl.reshape(f[:, None] * EMAX + c[None, :], (BE,))
    acc = tl.zeros((BM, BE), tl.float32)
    for group in range(tl.cdiv(NI, BN)):
        n = group * BN + rn
        dy = tl.load(
            DY + p * M * NMAX + m[:, None] * NMAX + n[None, :],
            (m[:, None] < M) & (n[None, :] < NI),
            other=0,
        ).to(tl.bfloat16)
        w = tl.load(
            W + p * NMAX * K + n[:, None] * K + original[None, :],
            (n[:, None] < NI) & ((original[None, :] // EMAX) < F),
            other=0,
        ).to(tl.bfloat16)
        acc = tl.dot(dy, w, acc)
    de = tl.reshape(acc.to(tl.bfloat16).to(tl.float32), (BM, BE // DT, DT))
    de = tl.where((m[:, None, None] < M) & (f[None, :, None] < F), de, 0.0)
    if D == 48:
        de = tl.where(c[None, None, :] < D, de, 0.0)
    x = tl.load(
        X + p * XPS + m[:, None] * XMS + f[None, :] * XFS,
        (m[:, None] < M) & (f[None, :] < F),
        other=0,
    )
    ew = (
        tl.load(
            EW + p * F * (EMAX - 1) + f[:, None] * (EMAX - 1) + c[None, :] - 1,
            (f[:, None] < F) & (c[None, :] > 0),
            other=0,
        )
        * 6.283185307179586
    )
    eb = (
        tl.load(
            EB + p * F * (EMAX - 1) + f[:, None] * (EMAX - 1) + c[None, :] - 1,
            (f[:, None] < F) & (c[None, :] > 0),
            other=0,
        )
        * 6.283185307179586
    )
    aw = tl.load(
        AW + p * F * EMAX + f[:, None] * EMAX + c[None, :], f[:, None] < F, other=0
    )
    theta = tl.fma(x[:, :, None], ew[None, :, :], eb[None, :, :])
    emb = tl.where(c[None, None, :] == 0, x[:, :, None], libdevice.cos(theta))
    gc = de * aw[None, :, :]
    gt = tl.where(c[None, None, :] > 0, (-libdevice.sin(theta)) * gc, 0.0)
    dx = tl.sum(gt * ew[None, :, :] + tl.where(c[None, None, :] == 0, gc, 0.0), 2)
    tl.store(
        DX + p * M * F + m[:, None] * F + f[None, :],
        dx,
        (m[:, None] < M) & (f[None, :] < F),
    )
    dest = ((p * F + f[:, None]) * CHUNKS + chunk) * EMAX + c[None, :]
    tl.store(PAW + dest, tl.sum(de * emb, 0), f[:, None] < F)
    tl.store(PAB + dest, tl.sum(de, 0), f[:, None] < F)
    tl.store(PEW + dest, tl.sum(gt * x[:, :, None], 0), f[:, None] < F)
    tl.store(PEB + dest, tl.sum(gt, 0), f[:, None] < F)


def _project(inputs):
    plan = _plan(inputs)
    x, cat, ew, eb, aw, ab, w, bias, _dims, widths = inputs
    p, m, f = x.shape
    n, k = w.shape[-2:]
    e = aw.shape[-1]
    y = torch.empty((p, m, n), device=x.device, dtype=torch.bfloat16)
    for d, members in plan['dimension_groups']:
        _forward[(triton.cdiv(m, 32), triton.cdiv(n, 128), members.numel())](
            x,
            cat,
            ew,
            eb,
            aw,
            ab,
            w,
            bias,
            members,
            widths,
            y,
            m,
            n,
            f,
            e,
            k,
            cat.shape[-1],
            d,
            *x.stride(),
            *cat.stride(),
            32,
            128,
            64,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return y


def _gradients(inputs, dy):
    plan = _plan(inputs)
    x, cat, ew, eb, aw, ab, w, _bias, _dims, widths = inputs
    p, m, f = x.shape
    n, k = w.shape[-2:]
    e = aw.shape[-1]
    dy = dy.contiguous()
    dw = torch.zeros_like(w)  # Mandatory zero rows/columns omitted by compact scatter.
    bm = 64
    be = 128
    chunks = triton.cdiv(m, bm)
    partials = [
        torch.zeros((p, f, chunks, e), device=x.device, dtype=torch.float32)
        for _ in range(4)
    ]
    dx = torch.empty((p, m, f), device=x.device, dtype=torch.float32)
    for d, ni, members in plan['groups']:
        bn = 128 if ni == 384 else min(512, triton.next_power_of_2(ni))
        warps = 4 if bn <= 128 else 8
        _dw[
            (
                triton.cdiv(ni, bn),
                triton.cdiv(f * d + cat.shape[-1], 64),
                members.numel(),
            )
        ](
            x,
            cat,
            ew,
            eb,
            aw,
            ab,
            dy,
            members,
            dw,
            m,
            n,
            f,
            e,
            k,
            cat.shape[-1],
            d,
            ni,
            *x.stride(),
            *cat.stride(),
            bn,
            64,
            64,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
        bnx = min(128, triton.next_power_of_2(ni))
        _dx[(triton.cdiv(f, be // triton.next_power_of_2(d)), chunks, members.numel())](
            x,
            ew,
            eb,
            aw,
            w,
            dy,
            members,
            dx,
            *partials,
            m,
            n,
            f,
            e,
            k,
            d,
            ni,
            chunks,
            *x.stride(),
            bm,
            be,
            bnx,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )
    daw, dab, dew, deb = [part.sum(2) for part in partials]
    dew = dew[..., 1:] * (2 * torch.pi)
    deb = deb[..., 1:] * (2 * torch.pi)
    row_mask = torch.arange(n, device=x.device)[None] < widths[:, None]
    db = (dy.float() * row_mask[:, None]).sum(1).bfloat16().float()
    return (dx, None, dew, deb, daw, dab, dw, db, None, None)


class _FusedFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        ctx.save_for_backward(*inputs)
        return _project(inputs)

    @staticmethod
    def backward(ctx, dy):
        result = _gradients(ctx.saved_tensors, dy)
        return tuple(
            v if ctx.needs_input_grad[i] else None for i, v in enumerate(result)
        )


def project(x, cat, emb, linear):
    """Use native execution for shapes outside the tested kernel layout."""
    dims, widths = emb.d_embedding, linear.out_features
    if (
        dims is None
        or widths is None
        or linear.bias is None
        or any(
            t.device != x.device or t.shape != (x.shape[0],) or t.is_inference()
            for t in (dims, widths)
        )
        # CUDA grid y/z limits for the backward tiles.
        or linear.weight.shape[2] > 65535 * 64
        or x.shape[0] > 65535
        or x.shape[1] > 65535 * 64
        or x.shape[2] == 0
        or x.numel() * emb.max_d_embedding >= 2**31
    ):
        return None
    params = (
        emb.weight,
        emb.bias,
        emb.elementwise_affine_weight,
        emb.elementwise_affine_bias,
        linear.weight,
        linear.bias,
    )
    if any(
        t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device
        for t in params
    ):
        return None
    if (
        cat.ndim != 3
        or cat.requires_grad
        or cat.device != x.device
        or cat.shape[:2] != x.shape[:2]
        or linear.weight.shape[2] != x.shape[2] * emb.max_d_embedding + cat.shape[2]
        or not widths.is_contiguous()
        or not dims.is_contiguous()
        # Include strided input views in the signed 32-bit offset check.
        or any(
            sum(
                (size - 1) * stride
                for size, stride in zip(t.shape, t.stride(), strict=True)
            )
            >= 2**31
            for t in (x, cat)
        )
        or max(
            linear.weight.numel(),
            x.numel(),
            cat.numel(),
            x.shape[0] * x.shape[1] * linear.weight.shape[1],
        )
        >= 2**31
    ):
        return None
    inputs = (x, cat, *params, dims, widths)
    if not _plan(inputs)['supported']:
        return None
    with torch.cuda.device(x.device):
        return _FusedFirst.apply(*inputs)
