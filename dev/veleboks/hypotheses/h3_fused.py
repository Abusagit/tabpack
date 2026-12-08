"""Experimental implicit-GEMM cosine embeddings/first Linear fusion.

Only forward avoids global embedding materialization. Backward recomputes the eager
reference and delegates its derivatives to autograd; its cost is part of timing.
Default TabPack behavior is untouched unless install() is explicitly called.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tabpackage import nn

_ORIGINAL_FORWARD = nn.TabPack.forward
_INSTALLED = False


@triton.jit
def _implicit_embedding_gemm(
    X, C, EW, EB, AW, AB, W, BIAS, EDIM, WIDTH, Y,
    M: tl.constexpr, N: tl.constexpr, F: tl.constexpr, E: tl.constexpr,
    K: tl.constexpr, NC: tl.constexpr,
    XPS: tl.constexpr, XMS: tl.constexpr, XFS: tl.constexpr,
    CPS: tl.constexpr, CMS: tl.constexpr, CCS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    p = tl.program_id(2)
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    d_emb = tl.load(EDIM + p)
    width = tl.load(WIDTH + p)
    acc = tl.zeros((BM, BN), tl.float32)
    for ki in range(tl.cdiv(K, BK)):
        k = ki * BK + rk
        f = k // E
        channel = k % E
        is_num = k < F * E
        x = tl.load(X + p * XPS + rm[:, None] * XMS + f[None, :] * XFS,
                    (rm[:, None] < M) & is_num[None, :], other=0)
        ew = tl.load(EW + p * F * (E - 1) + f * (E - 1) + channel - 1,
                     is_num & (channel > 0), other=0)
        eb = tl.load(EB + p * F * (E - 1) + f * (E - 1) + channel - 1,
                     is_num & (channel > 0), other=0)
        aw = tl.load(AW + p * F * E + k, is_num, other=0)
        ab = tl.load(AB + p * F * E + k, is_num, other=0)
        # Match the FP32 parameter scaling and elementwise addcmul before BF16 dot.
        ew = ew * 6.283185307179586
        eb = eb * 6.283185307179586
        argument = tl.fma(x, ew[None, :], eb[None, :])
        embedding = tl.where(channel[None, :] == 0, x, libdevice.cos(argument))
        value = tl.fma(aw[None, :], embedding, ab[None, :])
        value = tl.where(channel[None, :] < d_emb, value, 0.)
        if NC > 0:
            cat = tl.load(C + p * CPS + rm[:, None] * CMS + (k[None, :] - F * E) * CCS,
                          (rm[:, None] < M) & ~is_num[None, :] & (k[None, :] < K), other=0)
            value = tl.where(is_num[None, :], value, cat)
        value = tl.where((rm[:, None] < M) & (k[None, :] < K), value, 0.)
        weight = tl.load(W + p * N * K + rn[None, :] * K + k[:, None],
                         (k[:, None] < K) & (rn[None, :] < N), other=0)
        acc = tl.dot(value.to(tl.bfloat16), weight.to(tl.bfloat16), acc)
    bias = tl.load(BIAS + p * N + rn, rn < N, other=0).to(tl.bfloat16).to(tl.float32)
    out = (acc + bias[None, :]).to(tl.bfloat16)
    out = tl.where(rn[None, :] < width, out, 0.)
    tl.store(Y + p * M * N + rm[:, None] * N + rn[None, :], out,
             (rm[:, None] < M) & (rn[None, :] < N))


def eager_first(x, cat, ew, eb, aw, ab, w, bias, dimensions, widths):
    """The original FP32 embedding arithmetic followed by autocast BF16 Linear."""
    e = aw.shape[-1]
    mask = (torch.arange(e, device=x.device)[None] < dimensions[:, None]).float().unsqueeze(-2)
    aw, ab = aw * mask, ab * mask
    scaled_w, scaled_b = ew * (2 * torch.pi), eb * (2 * torch.pi)
    t = torch.addcmul(scaled_b.unsqueeze(1), scaled_w.unsqueeze(1), x[..., None])
    t = torch.cos(t)
    t = torch.cat((x[..., None], t), -1)
    t = torch.addcmul(ab.unsqueeze(1), aw.unsqueeze(1), t).flatten(-2)
    if cat.shape[-1]:
        t = torch.cat((t, cat), -1)
    out = torch.baddbmm(bias.unsqueeze(1), t, w.transpose(-2, -1))
    mask_out = torch.arange(w.shape[1], device=x.device)[None] < widths[:, None]
    return out * mask_out.to(out.dtype).unsqueeze(1)


class FusedFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cat, ew, eb, aw, ab, w, bias, dimensions, widths):
        p, m, f = x.shape
        n, k = w.shape[-2:]
        e = aw.shape[-1]
        if e < 2:
            raise ValueError('H3 prototype requires cosine embedding dimension >=2')
        y = torch.empty((p, m, n), dtype=torch.bfloat16, device=x.device)
        _implicit_embedding_gemm[(triton.cdiv(m, 64), triton.cdiv(n, 128), p)](
            x, cat, ew, eb, aw, ab, w, bias, dimensions, widths, y,
            m, n, f, e, k, cat.shape[-1], *x.stride(), *cat.stride(),
            64, 128, 64, num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, cat, ew, eb, aw, ab, w, bias, dimensions, widths)
        return y

    @staticmethod
    def backward(ctx, dy):
        # Checkpoint-style recomputation deliberately charges full eager backward.
        saved = ctx.saved_tensors
        needs = ctx.needs_input_grad
        with torch.enable_grad(), torch.autocast('cuda', torch.bfloat16):
            leaves = [v.detach().requires_grad_(needs[i]) for i, v in enumerate(saved[:8])]
            result = eager_first(*leaves, *saved[8:])
            selected = [v for i, v in enumerate(leaves) if needs[i]]
            values = torch.autograd.grad(result, selected, dy, allow_unused=True) if selected else []
        iterator = iter(values)
        gradients = [next(iterator) if needs[i] else None for i in range(8)]
        return (*gradients, None, None)


def _remaining_backbone(backbone, x, pack_idx):
    if backbone.forward_impl is nn.MLPBackbonePack.ForwardImpl.DENSE:
        depths = nn._get_tensor_pack(backbone.n_blocks, pack_idx)
        for i, block in enumerate(backbone.blocks[1:], 1):
            updated = block(x, pack_idx)
            x = updated if depths is None else torch.where((i < depths)[:, None, None], updated, x)
        return x
    indices = backbone._get_active_local_pack_idx_by_block(pack_idx)
    index_copy = torch.Tensor.index_copy if torch.is_grad_enabled() else torch.Tensor.index_copy_
    for block, active in zip(backbone.blocks[1:], indices[1:], strict=True):
        if active is None:
            x = block(x, pack_idx)
        elif active.numel():
            actual = active if pack_idx is None else pack_idx[active]
            x = index_copy(x, 0, active, block(x.index_select(0, active), actual))
        else:
            break
    return x


def fused_tabpack_forward(self, x_num, x_cat, pack_idx=None):
    supported = (
        isinstance(self.num_module, nn.CosineEmbeddingsPack)
        and x_num is not None and x_num.is_cuda
        and torch.is_autocast_enabled('cuda')
        and torch.get_autocast_dtype('cuda') == torch.bfloat16
    )
    if not supported:
        return _ORIGINAL_FORWARD(self, x_num, x_cat, pack_idx)
    emb = self.num_module
    block = self.backbone.blocks[0]
    linear = block.linear
    x = self.pack_view(x_num, pack_idx)
    cat = (self.pack_view(self.cat_module(x_cat).float(), pack_idx)
           if self.cat_module is not None else x.new_empty((*x.shape[:2], 0)))
    get = lambda v: nn._get_tensor_pack(v, pack_idx)
    dimensions = get(emb.d_embedding)
    if dimensions is None:
        dimensions = torch.full((x.shape[0],), emb.max_d_embedding, device=x.device, dtype=torch.long)
    widths = get(linear.out_features)
    if widths is None:
        widths = torch.full((x.shape[0],), linear.max_out_features, device=x.device, dtype=torch.long)
    bias = get(linear.bias)
    if bias is None:
        bias = x.new_zeros((x.shape[0], linear.max_out_features))
    y = FusedFirst.apply(x, cat, get(emb.weight), get(emb.bias),
                         get(emb.elementwise_affine_weight), get(emb.elementwise_affine_bias),
                         get(linear.weight), bias, dimensions, widths)
    y = block.activation(y, pack_idx) if isinstance(block.activation, nn.ModulePack) else block.activation(y)
    y = block.dropout(y, pack_idx)
    y = _remaining_backbone(self.backbone, y, pack_idx)
    return self.output(y, pack_idx)


def install():
    global _INSTALLED
    if not _INSTALLED:
        nn.TabPack.forward = fused_tabpack_forward
        _INSTALLED = True
