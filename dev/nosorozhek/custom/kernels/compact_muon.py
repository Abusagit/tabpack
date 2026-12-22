"""Compact matrix workspaces for grouped Newton-Schulz."""

import torch
import triton
import triton.language as tl

from ..compact_parameters import parameter_layout
from ..gram_utils import (
    GRAM_COEFFICIENTS,
    GRAM_RESET_ITERATION,
    estimate_newton_schulz_flops,
)
from .compact_layout import COPY_BLOCK, MatrixLayout, matrix_fields
from .grouped_gemm import CompactGemm
from .utils import _locate_matrix


@triton.jit
def _norm_tiles(
    data,
    table,
    prefix,
    count,
    parts,
    GRAM: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, cols, stride, offset = matrix_fields(table, model)
    x = tl.load(
        data + offset + local, (local // stride < rows) & (local % stride < cols), 0
    )
    if not GRAM:
        x = x.to(tl.bfloat16).to(tl.float32)
    tl.store(parts + pid, tl.sum(x * x, 0))


@triton.jit
def _norms(parts, prefix, norms, GRAM: tl.constexpr, BLOCK: tl.constexpr):
    model = tl.program_id(0)
    start, end = tl.load(prefix + model), tl.load(prefix + model + 1)
    block = tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    for i in range(tl.cdiv(end - start, BLOCK)):
        index = start + i * BLOCK + block
        total += tl.load(parts + index, index < end, 0)
    norm = tl.sqrt(tl.sum(total, 0))
    if not GRAM:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        norm = (norm + 1e-7).to(tl.bfloat16).to(tl.float32)
    else:
        norm += 1e-7
    tl.store(norms + model, norm)


@triton.jit
def _normalize(
    data,
    dst,
    table,
    prefix,
    count,
    norms,
    GRAM: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, cols, stride, offset = matrix_fields(table, model)
    valid = (local // stride < rows) & (local % stride < cols)
    x = tl.load(data + offset + local, valid, 0)
    if not GRAM:
        x = x.to(tl.bfloat16).to(tl.float32)
    norm = tl.load(norms + model)
    tl.store(dst + offset + local, x / norm, local // stride < rows)


@triton.jit
def _add_eye(
    src,
    dst,
    table,
    prefix,
    count,
    alpha: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    model = _locate_matrix(prefix, count, pid, STEPS)
    local = (pid - tl.load(prefix + model)) * BLOCK + tl.arange(0, BLOCK)
    rows, cols, stride, offset = matrix_fields(table, model)
    r, c = local // stride, local % stride
    x = tl.load(src + offset + local, (r < rows) & (c < cols), 0).to(tl.float32)
    tl.store(dst + offset + local, x + tl.where(r == c, alpha, 0), r < rows)


class CompactNewtonSchulz:
    def __init__(self, module, options):
        device = module.weight.device
        self.x_layout = parameter_layout(module.weight)
        self.transpose = module.max_out_features > module.max_in_features
        shapes = [(c, r) if self.transpose else (r, c) for r, c in self.x_layout.shapes]
        self.square_layout = MatrixLayout([(r, r) for r, _ in shapes], device)
        block_m, block_n, block_k, *_ = options
        operations = (
            [(r, r, c) for r, c in shapes],
            [(r, r, r) for r, _ in shapes],
            [(r, c, r) for r, c in shapes],
        )
        self.gram, self.square, self.apply = (
            CompactGemm(op, device, block_m, block_n) for op in operations
        )
        self.flops = tuple(
            sum(
                2
                * triton.cdiv(m, block_m)
                * block_m
                * triton.cdiv(n, block_n)
                * block_n
                * triton.cdiv(k, block_k)
                * block_k
                for m, n, k in op
            )
            for op in operations
        )
        self.capture = None

    def _normalized(self, update, gram):
        layout = self.x_layout
        prefix, tiles = layout.prefix
        parts = update.new_empty(tiles, dtype=torch.float32)
        norms = update.new_empty(layout.count, dtype=torch.float32)
        x = torch.empty_like(update, dtype=torch.float16 if gram else torch.bfloat16)
        _norm_tiles[(tiles,)](
            update,
            layout.table,
            prefix,
            layout.count,
            parts,
            gram,
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        _norms[(layout.count,)](parts, prefix, norms, gram, COPY_BLOCK)
        _normalize[(tiles,)](
            update,
            x,
            layout.table,
            prefix,
            layout.count,
            norms,
            gram,
            layout.count.bit_length(),
            COPY_BLOCK,
        )
        return x

    def __call__(self, update, steps, *, gram=False, replay=False):
        regular_flops, gram_flops = estimate_newton_schulz_flops(self.flops, steps)
        gram = gram and gram_flops < regular_flops
        if gram and replay and steps and not torch.cuda.is_current_stream_capturing():
            from .gram_newton_schulz import replay_gram

            self.capture, output = replay_gram(
                self.capture,
                update,
                steps,
                lambda x, n: self._run(x, n, True),
            )
            return output
        return self._run(update, steps, gram)

    def _run(self, update, steps, gram):
        x = self._normalized(update, gram)
        if not steps:
            return x
        xt, sq = self.x_layout.table, self.square_layout.table
        t = self.transpose
        g = x.new_zeros(self.square_layout.numel)
        z = torch.zeros_like(g)
        result = torch.zeros_like(x)

        def make_gram():
            self.gram(x, x, g, xt, xt, sq, transpose_a=t, transpose_b=not t)

        def apply(q, *, transpose=False, beta=0.0):
            self.apply(
                q,
                x,
                result,
                sq,
                xt,
                xt,
                transpose_a=transpose,
                transpose_b=t,
                transpose_dst=t,
                add=x if beta else None,
                add_layout=xt,
                transpose_add=t,
                beta=beta,
            )

        if not gram:
            for _ in range(steps):
                make_gram()
                self.square(
                    g,
                    g,
                    z,
                    sq,
                    sq,
                    sq,
                    add=g,
                    add_layout=sq,
                    alpha=2.0315,
                    beta=-4.7750,
                )
                apply(z, beta=3.4445)
                x, result = result, x
            return x

        q = torch.zeros_like(g)
        q_next = torch.zeros_like(g)
        rz = torch.zeros_like(g)
        make_gram()
        for step, (a, b, c) in enumerate(GRAM_COEFFICIENTS[:steps]):
            if step == GRAM_RESET_ITERATION:
                apply(q, transpose=t)
                x, result = result, x
                make_gram()
            self.square(g, g, z, sq, sq, sq, add=g, add_layout=sq, alpha=c, beta=b)
            if step in (0, GRAM_RESET_ITERATION):
                layout = self.square_layout
                prefix, tiles = layout.prefix
                _add_eye[(tiles,)](
                    z,
                    q,
                    sq,
                    prefix,
                    layout.count,
                    a,
                    layout.count.bit_length(),
                    COPY_BLOCK,
                )
            else:
                self.square(q, z, q_next, sq, sq, sq, add=q, add_layout=sq, beta=a)
                q, q_next = q_next, q
            if step + 1 < steps and step + 1 != GRAM_RESET_ITERATION:
                self.square(g, z, rz, sq, sq, sq, add=g, add_layout=sq, beta=a)
                self.square(z, rz, g, sq, sq, sq, add=rz, add_layout=sq, beta=a)
        apply(q, transpose=t)
        return result
