"""Rectangular plans and feature transfer for active-only fixed-slot layers."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from tabpack_experimental.grouped_gemm import grouped_dot


@triton.jit
def _rectangular_dw_db(
    DZ,
    X,
    DW,
    DB,
    Descriptors,
    Tasks,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    task = tl.program_id(0)
    member = tl.load(Tasks + task * 3)
    tile_m = tl.load(Tasks + task * 3 + 1)
    tile_n = tl.load(Tasks + task * 3 + 2)
    desc = Descriptors + member * 13
    zo = tl.load(desc)
    xo = tl.load(desc + 1)
    wo = tl.load(desc + 2)
    outputs = tl.load(desc + 3)
    inputs = tl.load(desc + 4)
    batch = tl.load(desc + 5)
    z_stride = tl.load(desc + 7)
    x_stride = tl.load(desc + 8)
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    dw = tl.zeros((BM, BN), tl.float32)
    db = tl.zeros((BM,), tl.float32)
    for start in range(tl.cdiv(batch, BK)):
        k = start * BK + tl.arange(0, BK)
        # Features are contiguous for both packed and member-major inputs.
        dz = tl.load(
            DZ + zo + k[:, None] * z_stride + rows[None, :],
            (k[:, None] < batch) & (rows[None, :] < outputs),
            0,
        )
        x = tl.load(
            X + xo + k[:, None] * x_stride + cols[None, :],
            (k[:, None] < batch) & (cols[None, :] < inputs),
            0,
        )
        dw = tl.dot(tl.trans(dz), x, dw)
        if tile_n == 0:
            db += tl.sum(dz.to(tl.float32), axis=0)
    if tile_n == 0:
        bo = tl.load(desc + 12)
        tl.store(DB + bo + rows, db.to(DZ.dtype.element_ty), rows < outputs)
    tl.store(
        DW + wo + rows[:, None] * inputs + cols[None, :],
        dw.to(DZ.dtype.element_ty),
        (rows[:, None] < outputs) & (cols[None, :] < inputs),
    )


@triton.jit
def _bias_gradient(DZ, DB, Descriptors, Tasks, BM: tl.constexpr, BN: tl.constexpr):
    task = tl.program_id(0)
    member = tl.load(Tasks + task * 2)
    column_tile = tl.load(Tasks + task * 2 + 1)
    desc = Descriptors + member * 13
    base = tl.load(desc + 2)
    batch = tl.load(desc + 3)
    width = tl.load(desc + 4)
    stride = tl.load(desc + 10)
    bias_base = tl.load(desc + 12)
    rows = tl.arange(0, BM)
    columns = column_tile * BN + tl.arange(0, BN)
    total = tl.zeros((BN,), tl.float32)
    for start in range(tl.cdiv(batch, BM)):
        r = start * BM + rows
        values = tl.load(
            DZ + base + r[:, None] * stride + columns[None, :],
            (r[:, None] < batch) & (columns[None, :] < width),
            0,
        )
        total += tl.sum(values.to(tl.float32), 0)
    tl.store(DB + bias_base + columns, total.to(DZ.dtype.element_ty), columns < width)


def matrix_shapes(values):
    shapes = tuple(
        (int(v), int(v)) if isinstance(v, int) else tuple(map(int, v)) for v in values
    )
    if not shapes or any(len(s) != 2 or min(s) < 1 for s in shapes):
        raise ValueError('Expected positive widths or (output, input) matrix shapes')
    return shapes


def active_members(active, count):
    ids = tuple(range(count)) if active is None else tuple(map(int, active))
    if len(set(ids)) != len(ids) or any(i < 0 or i >= count for i in ids):
        raise ValueError('Expected unique valid candidate IDs')
    return ids


class FixedSlotGemm:
    """Dimensions and offsets are runtime descriptors shared by all GEMMs.

    Descriptors are (Aoff, Boff, Coff, M, N, K, Am, Ak, Bk, Bn, Cm, 0, biasoff).
    Output columns are contiguous. Inputs may have arbitrary nonnegative strides.
    Descriptor rows are permanent candidate IDs; tasks select the active rows.
    """

    def __init__(self, descriptors, active, *, device, tile=(64, 64, 32)):
        self.active = active_members(active, len(descriptors))
        self.tile = tuple(tile)
        if any(v < 16 or v & (v - 1) for v in self.tile):
            raise ValueError('Expected power-of-two tiles >= 16')
        if any(
            len(d) != 13
            or min(d[:3]) < 0
            or min(d[3:6]) < 1
            or min(d[6:11]) < 0
            or d[12] < 0
            for d in descriptors
        ):
            raise ValueError('Invalid GEMM descriptor')
        self.descriptors = torch.tensor(descriptors, dtype=torch.int64, device=device)
        bm, bn, _ = self.tile
        tasks = [
            (i, m, n)
            for i in self.active
            for m in range((descriptors[i][3] + bm - 1) // bm)
            for n in range((descriptors[i][4] + bn - 1) // bn)
        ]
        tasks.sort(key=lambda t: -descriptors[t[0]][5])
        self.tasks = torch.tensor(tasks, dtype=torch.int32, device=device).reshape(
            -1, 3
        )

    def run(
        self,
        a,
        b,
        out,
        *,
        bias=None,
        addend=None,
        alpha=1.0,
        beta=0.0,
        round_output=False,
        relu_mask=None,
        relu=False,
        dropout_keep=None,
        dropout_seed=None,
    ):
        low_precision = (torch.float16, torch.bfloat16)
        storage_types = (*low_precision, torch.float32)
        if (
            a.dtype not in low_precision
            or b.dtype not in storage_types
            or out.dtype
            not in (storage_types if round_output else (a.dtype, torch.float32))
            or any(t.device != self.descriptors.device for t in (a, b, out))
        ):
            raise ValueError('Expected CUDA GEMM buffers with FP16/BF16 compute')
        if beta and addend is None:
            raise ValueError('A nonzero beta requires an addend')
        if len(self.tasks):
            grouped_dot[(len(self.tasks),)](
                a,
                b,
                bias,
                out,
                self.descriptors,
                self.tasks,
                *self.tile,
                bias is not None,
                addend,
                alpha,
                beta,
                round_output,
                relu_mask,
                dropout_keep,
                dropout_seed,
                relu or relu_mask is not None,
                num_warps=4,
            )
        return out


class RectangularFixedSlotPlan:
    """Grouped linear plans with optional member-major input and dX."""

    def __init__(
        self,
        shapes,
        batch,
        active=None,
        *,
        device='cuda',
        tile=(64, 64, 32),
        member_major=False,
    ):
        self.shapes = matrix_shapes(shapes)
        self.batch = int(batch)
        if self.batch < 1:
            raise ValueError('Expected a positive batch size')
        self.active = active_members(active, len(self.shapes))
        layout = self.active
        if member_major and len({self.shapes[i][1] for i in layout}) > 1:
            raise ValueError('Member-major input requires uniform input widths')
        offsets = {}
        self.inputs = self.outputs = 0
        for i in layout:
            offsets[i] = self.inputs, self.outputs
            h, d = self.shapes[i]
            self.inputs += d
            self.outputs += h
        self.bias_size = sum(h for h, d in self.shapes)
        self.weight_size = sum(h * d for h, d in self.shapes)
        fw, dx, dw, bt = [], [], [], []
        bo = wo = 0
        for i, (h, d) in enumerate(self.shapes):
            xo, yo = offsets.get(i, (0, 0))
            # X and dX follow the local route. Y stays batch-major and W stays fixed.
            stride = self.inputs
            if member_major:
                xo *= batch
                stride = d
            fw.append((xo, wo, yo, batch, h, d, stride, 1, 1, d, self.outputs, 0, bo))
            dx.append((yo, wo, xo, batch, d, h, self.outputs, 1, d, 1, stride, 0, 0))
            dw.append((yo, xo, wo, h, d, batch, 1, self.outputs, stride, 1, d, 0, bo))
            if i in self.active:
                bt.extend((i, n) for n in range((h + 31) // 32))
            bo += h
            wo += h * d
        self.forward = FixedSlotGemm(fw, self.active, device=device, tile=tile)
        self.input_grad = FixedSlotGemm(dx, self.active, device=device, tile=tile)
        self.weight_grad = FixedSlotGemm(dw, self.active, device=device, tile=tile)
        self.bias_tasks = torch.tensor(bt, dtype=torch.int32, device=device).reshape(
            -1, 2
        )


@triton.jit(
    do_not_specialize=['WIDTH', 'BATCH', 'SM', 'SB', 'SF'],
    do_not_specialize_on_alignment=['WIDTH', 'BATCH', 'SM', 'SB', 'SF'],
)
def _feature_columns(
    SRC,
    DST,
    MEMBERS,
    COLUMNS,
    WIDTH,
    BATCH,
    SM,
    SB,
    SF,
    SCATTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = j // WIDTH, j % WIDTH
    member = tl.load(MEMBERS + col)
    feature = tl.load(COLUMNS + col)
    valid = (row < BATCH) & (member >= 0)
    physical = member * SM + row * SB + feature * SF
    if SCATTER:
        value = tl.load(SRC + j, valid, 0)
        tl.store(DST + physical, value, valid)
    else:
        value = tl.load(SRC + physical, valid, 0)
        tl.store(DST + j, value, row < BATCH)


BACKWARD_COLUMNS = 16


class FeatureColumnTransfer:
    """Gather selected feature columns into active-only batch-major storage.

    Source is [local active member, batch, padded features]. Maps are explicit
    because flattened numerical embeddings contain per-feature padding gaps.
    """

    def __init__(self, columns, active, *, device, numerical_width=None):
        active = active_members(active, len(columns))
        if any(not c or min(c) < 0 or len(set(c)) != len(c) for c in columns):
            raise ValueError('Expected distinct nonnegative feature columns per member')
        self.active = active
        flat = [j for i in active for j in columns[i]]
        self.width = len(flat)
        self.max_column = max(flat, default=-1)
        self.members = torch.tensor(
            [local for local, i in enumerate(active) for _ in columns[i]],
            device=device,
            dtype=torch.int64,
        )
        self.columns = torch.tensor(flat, device=device, dtype=torch.int64)
        self.numerical_width = numerical_width
        self.numerical_tiles = None
        if numerical_width is not None and self.max_column >= numerical_width:
            # Build the sparse schedule while the native column map is still local.
            block = BACKWARD_COLUMNS
            ids = [
                start // block
                for start in range(0, self.width, block)
                if min(flat[start : start + block]) < numerical_width
            ]
            self.numerical_tiles = torch.tensor(ids, device=device, dtype=torch.int32)

    def pack(self, source, dtype):
        if (
            source.ndim != 3
            or source.shape[0] != len(self.active)
            or source.shape[2] <= self.max_column
            or source.device != self.members.device
            or dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError('Feature input does not match the prepared column map')
        return _GatherFeatureColumns.apply(source, self, dtype)


class _GatherFeatureColumns(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, plan, dtype):
        out = torch.empty(
            (source.shape[1], plan.width), device=source.device, dtype=dtype
        )
        if out.numel():
            _feature_columns[(triton.cdiv(out.numel(), 1024),)](
                source,
                out,
                plan.members,
                plan.columns,
                plan.width,
                source.shape[1],
                *source.stride(),
                False,
                1024,
            )
        ctx.plan, ctx.shape, ctx.dtype = plan, source.shape, source.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        plan = ctx.plan
        out = torch.zeros(ctx.shape, device=grad.device, dtype=ctx.dtype)
        grad = grad.contiguous()
        if grad.numel():
            _feature_columns[(triton.cdiv(grad.numel(), 1024),)](
                grad,
                out,
                plan.members,
                plan.columns,
                plan.width,
                out.shape[1],
                *out.stride(),
                True,
                1024,
            )
        return out, None, None
