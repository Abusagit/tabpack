"""Shared padded and compact grouped GEMM kernels."""

from itertools import accumulate

import torch
import triton
import triton.language as tl

from .compact_layout import matrix_fields
from .utils import GEMM_CONFIGS, _locate_matrix, resolve_matmul_dtypes


@triton.autotune(
    configs=GEMM_CONFIGS,
    key=[
        'count',
        'AM',
        'AR',
        'AC',
        'BM',
        'BR',
        'BC',
        'DM',
        'DR',
        'DC',
        'BLOCK_M',
        'BLOCK_N',
        'HAS_ADDEND',
        'INPUT_PRECISION',
        'COMPACT',
        'TRANSPOSE_A',
        'TRANSPOSE_B',
        'TRANSPOSE_C',
        'TRANSPOSE_D',
        'HAS_BIAS',
    ],
)
@triton.jit
def _grouped_gemm(
    A,
    B,
    C,
    D,
    sizes,
    prefix,
    count,
    AM,
    AR,
    AC,
    BM,
    BR,
    BC,
    CM,
    CR,
    CC,
    DM,
    DR,
    DC,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    A_layout=None,
    B_layout=None,
    C_layout=None,
    D_layout=None,
    bias=None,
    bias_layout=None,
    COMPACT: tl.constexpr = False,
    TRANSPOSE_A: tl.constexpr = False,
    TRANSPOSE_B: tl.constexpr = False,
    TRANSPOSE_C: tl.constexpr = False,
    TRANSPOSE_D: tl.constexpr = False,
    HAS_BIAS: tl.constexpr = False,
):
    """Write one tile of D = ALPHA * (A @ B) + BETA * C per program.

    sizes holds the M, N, and K dimensions for count matrices. prefix holds
    their cumulative tile counts. The M/R/C suffixes on A/B/C/D stride
    arguments mean matrix, row, and column. BLOCK_M/N/K set tile sizes.
    Binary search picks the matrix, then the loop reduces over its valid K.
    """
    pid = tl.program_id(0)
    matrix = _locate_matrix(prefix, count, pid, SEARCH_STEPS)
    local = pid - tl.load(prefix + matrix)
    m = tl.load(sizes + matrix)
    n = tl.load(sizes + count + matrix)
    k = tl.load(sizes + 2 * count + matrix)
    column_tiles = tl.cdiv(n, BLOCK_N)
    r = (local // column_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = (local % column_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    if COMPACT:
        _, _, a_stride, a_offset = matrix_fields(A_layout, matrix)
        _, _, b_stride, b_offset = matrix_fields(B_layout, matrix)
        _, _, d_stride, d_offset = matrix_fields(D_layout, matrix)
        A += a_offset
        B += b_offset
        D += d_offset
        AR, AC = (1, a_stride) if TRANSPOSE_A else (a_stride, 1)
        BR, BC = (1, b_stride) if TRANSPOSE_B else (b_stride, 1)
        DR, DC = (1, d_stride) if TRANSPOSE_D else (d_stride, 1)
        if HAS_ADDEND:
            _, _, c_stride, c_offset = matrix_fields(C_layout, matrix)
            C += c_offset
            CR, CC = (1, c_stride) if TRANSPOSE_C else (c_stride, 1)
    else:
        A += matrix * AM
        B += matrix * BM
        C += matrix * CM
        D += matrix * DM
    acc = tl.zeros((BLOCK_M, BLOCK_N), ACC_DTYPE)
    for start in range(tl.cdiv(k, BLOCK_K)):
        q = start * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            A + r[:, None] * AR + q[None, :] * AC,
            (r[:, None] < m) & (q[None, :] < k),
            other=0,
        )
        b = tl.load(
            B + q[:, None] * BR + c[None, :] * BC,
            (q[:, None] < k) & (c[None, :] < n),
            other=0,
        )
        acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)
    if HAS_ADDEND:
        add = tl.load(
            C + r[:, None] * CR + c[None, :] * CC,
            (r[:, None] < m) & (c[None, :] < n),
            other=0,
        )
        acc = ALPHA * acc + BETA * add.to(ACC_DTYPE)
    else:
        acc = ALPHA * acc
    if HAS_BIAS:
        _, _, _, bias_offset = matrix_fields(bias_layout, matrix)
        acc += tl.load(bias + bias_offset + c, c < n, 0)[None, :]
    tl.store(
        D + r[:, None] * DR + c[None, :] * DC,
        acc,
        (r[:, None] < m) & (c[None, :] < n),
    )


class CompactGemm:
    def __init__(self, shapes, device, block_m=64, block_n=64):
        m, n, k = zip(*shapes)
        self.count = len(shapes)
        self.sizes = torch.tensor([m, n, k], dtype=torch.int32, device=device)
        self.block_m, self.block_n = block_m, block_n
        counts = [
            triton.cdiv(r, block_m) * triton.cdiv(c, block_n) for r, c in zip(m, n)
        ]
        prefix = list(accumulate(counts, initial=0))
        self.prefix = torch.tensor(prefix, dtype=torch.int32, device=device)
        self.tiles = prefix[-1]
        self.maxima = max(m), max(n), max(k)

    def __call__(
        self,
        a,
        b,
        dst,
        a_layout,
        b_layout,
        dst_layout,
        *,
        transpose_a=False,
        transpose_b=False,
        transpose_dst=False,
        bias=None,
        bias_layout=None,
        add=None,
        add_layout=None,
        transpose_add=False,
        alpha=1.0,
        beta=0.0,
    ):
        _, acc_dtype, input_precision = resolve_matmul_dtypes(a, b)
        m, n, k = self.maxima
        _grouped_gemm[(self.tiles,)](
            a,
            b,
            add,
            dst,
            self.sizes,
            self.prefix,
            self.count,
            0,
            m,
            k,
            0,
            k,
            n,
            0,
            0,
            0,
            0,
            m,
            n,
            alpha,
            beta,
            HAS_ADDEND=add is not None,
            BLOCK_M=self.block_m,
            BLOCK_N=self.block_n,
            SEARCH_STEPS=self.count.bit_length(),
            ACC_DTYPE=acc_dtype,
            INPUT_PRECISION=input_precision,
            A_layout=a_layout,
            B_layout=b_layout,
            C_layout=add_layout,
            D_layout=dst_layout,
            bias=bias,
            bias_layout=bias_layout,
            COMPACT=True,
            TRANSPOSE_A=transpose_a,
            TRANSPOSE_B=transpose_b,
            TRANSPOSE_C=transpose_add,
            TRANSPOSE_D=transpose_dst,
            HAS_BIAS=bias is not None,
        )
