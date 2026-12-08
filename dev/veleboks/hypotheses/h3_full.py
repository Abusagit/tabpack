"""H3 second stage: regenerate embeddings in dW and fuse embedding backward.

Neither forward nor backward writes the full embedding or dEmbedding activation.
Small batch-reduction partials are written for the embedding parameter gradients.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import h3_fused as base

_REFERENCE_FIRST = base.FusedFirst


@triton.jit
def _implicit_dw(X, C, EW, EB, AW, AB, DY, EDIM, WIDTH, DW,
                 M: tl.constexpr, N: tl.constexpr, F: tl.constexpr, E: tl.constexpr,
                 K: tl.constexpr, NC: tl.constexpr,
                 XPS: tl.constexpr, XMS: tl.constexpr, XFS: tl.constexpr,
                 CPS: tl.constexpr, CMS: tl.constexpr, CCS: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr):
    p = tl.program_id(2)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    rb = tl.arange(0, BR)
    feature, channel = k // E, k % E
    is_num = k < F * E
    dim, width = tl.load(EDIM + p), tl.load(WIDTH + p)
    ew = tl.load(EW + p * F * (E - 1) + feature * (E - 1) + channel - 1,
                 is_num & (channel > 0), other=0) * 6.283185307179586
    eb = tl.load(EB + p * F * (E - 1) + feature * (E - 1) + channel - 1,
                 is_num & (channel > 0), other=0) * 6.283185307179586
    aw = tl.load(AW + p * F * E + k, is_num, other=0)
    ab = tl.load(AB + p * F * E + k, is_num, other=0)
    acc = tl.zeros((BN, BK), tl.float32)
    for batch_start in range(tl.cdiv(M, BR)):
        m = batch_start * BR + rb
        x = tl.load(X + p * XPS + m[:, None] * XMS + feature[None, :] * XFS,
                    (m[:, None] < M) & is_num[None, :], other=0)
        arg = tl.fma(x, ew[None, :], eb[None, :])
        embedding = tl.where(channel[None, :] == 0, x, libdevice.cos(arg))
        val = tl.fma(aw[None, :], embedding, ab[None, :])
        val = tl.where(channel[None, :] < dim, val, 0.)
        if NC > 0:
            cat = tl.load(C + p * CPS + m[:, None] * CMS + (k[None, :] - F * E) * CCS,
                          (m[:, None] < M) & ~is_num[None, :] & (k[None, :] < K), other=0)
            val = tl.where(is_num[None, :], val, cat)
        val = tl.where((m[:, None] < M) & (k[None, :] < K), val, 0.)
        dy = tl.load(DY + p * M * N + m[None, :] * N + rn[:, None],
                     (m[None, :] < M) & (rn[:, None] < width), other=0)
        acc = tl.dot(dy.to(tl.bfloat16), val.to(tl.bfloat16), acc)
    tl.store(DW + p * N * K + rn[:, None] * K + k[None, :],
             acc.to(tl.bfloat16).to(tl.float32), (rn[:, None] < N) & (k[None, :] < K))


@triton.jit
def _embedding_dx_params(X, EW, EB, AW, W, DY, EDIM, WIDTH, DX, PAW, PAB, PEW, PEB,
                         M: tl.constexpr, N: tl.constexpr, F: tl.constexpr, E: tl.constexpr,
                         K: tl.constexpr, CHUNKS: tl.constexpr,
                         XPS: tl.constexpr, XMS: tl.constexpr, XFS: tl.constexpr,
                         BM: tl.constexpr, BE: tl.constexpr, BN: tl.constexpr):
    feature = tl.program_id(0)
    chunk = tl.program_id(1)
    p = tl.program_id(2)
    m = chunk * BM + tl.arange(0, BM)
    e = tl.arange(0, BE)
    rn = tl.arange(0, BN)
    k = feature * E + e
    dim, width = tl.load(EDIM + p), tl.load(WIDTH + p)
    acc = tl.zeros((BM, BE), tl.float32)
    for nstart in range(tl.cdiv(N, BN)):
        n = nstart * BN + rn
        dy = tl.load(DY + p * M * N + m[:, None] * N + n[None, :],
                     (m[:, None] < M) & (n[None, :] < width), other=0)
        w = tl.load(W + p * N * K + n[:, None] * K + k[None, :],
                    (n[:, None] < N) & (e[None, :] < E), other=0)
        acc = tl.dot(dy.to(tl.bfloat16), w.to(tl.bfloat16), acc)
    # The reference bmm produces BF16 dEmbedding before its FP32 cast.
    de = acc.to(tl.bfloat16).to(tl.float32)
    de = tl.where((e[None, :] < dim) & (m[:, None] < M), de, 0.)
    x = tl.load(X + p * XPS + m * XMS + feature * XFS, m < M, other=0)
    ew = tl.load(EW + p * F * (E - 1) + feature * (E - 1) + e - 1,
                 (e > 0) & (e < E), other=0) * 6.283185307179586
    eb = tl.load(EB + p * F * (E - 1) + feature * (E - 1) + e - 1,
                 (e > 0) & (e < E), other=0) * 6.283185307179586
    aw = tl.load(AW + p * F * E + feature * E + e, e < E, other=0)
    arg = tl.fma(x[:, None], ew[None, :], eb[None, :])
    emb = tl.where(e[None, :] == 0, x[:, None], libdevice.cos(arg))
    gcos = de * aw[None, :]
    garg = (-libdevice.sin(arg)) * gcos
    garg = tl.where(e[None, :] > 0, garg, 0.)
    dx = tl.sum(garg * ew[None, :] + tl.where(e[None, :] == 0, gcos, 0.), 1)
    tl.store(DX + p * M * F + m * F + feature, dx, m < M)
    dest = ((p * F + feature) * CHUNKS + chunk) * E + e
    tl.store(PAW + dest, tl.sum(de * emb, 0), e < E)
    tl.store(PAB + dest, tl.sum(de, 0), e < E)
    tl.store(PEW + dest, tl.sum(garg * x[:, None], 0), e < E)
    tl.store(PEB + dest, tl.sum(garg, 0), e < E)


class FusedFullFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        return _REFERENCE_FIRST.forward(ctx, *inputs)

    @staticmethod
    def backward(ctx, dy):
        x, cat, ew, eb, aw, ab, w, bias, dimensions, widths = ctx.saved_tensors
        if ctx.needs_input_grad[1]:
            # Categorical inputs do not require gradients in the benchmark.
            return _REFERENCE_FIRST.backward(ctx, dy)
        p, m, f = x.shape
        n, k = w.shape[-2:]
        e = aw.shape[-1]
        dy = dy.contiguous()
        dw = torch.empty_like(w)
        _implicit_dw[(triton.cdiv(n, 128), triton.cdiv(k, 64), p)](
            x, cat, ew, eb, aw, ab, dy, dimensions, widths, dw,
            m, n, f, e, k, cat.shape[-1], *x.stride(), *cat.stride(),
            128, 64, 32, num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
        chunks = triton.cdiv(m, 32)
        partials = [torch.empty((p, f, chunks, e), dtype=torch.float32, device=x.device) for _ in range(4)]
        dx = torch.empty((p, m, f), dtype=torch.float32, device=x.device)
        _embedding_dx_params[(f, chunks, p)](
            x, ew, eb, aw, w, dy, dimensions, widths, dx, *partials,
            m, n, f, e, k, chunks, *x.stride(),
            32, max(16, triton.next_power_of_2(e)), 64,
            num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
        daw, dab, dew, deb = [t.sum(2) for t in partials]
        dew = dew[..., 1:] * (2 * torch.pi)
        deb = deb[..., 1:] * (2 * torch.pi)
        mask = torch.arange(n, device=x.device)[None] < widths[:, None]
        db = (dy.float() * mask[:, None]).sum(1).bfloat16().float()
        outputs = (dx, None, dew, deb, daw, dab, dw, db, None, None)
        return tuple(v if ctx.needs_input_grad[i] else None for i, v in enumerate(outputs))


def install():
    base.FusedFirst = FusedFullFirst
    base.install()
