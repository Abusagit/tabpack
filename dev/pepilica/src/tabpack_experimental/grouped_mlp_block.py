"""One fixed-slot MLP block for rectangular and square candidate matrices."""

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import nn
from torch.autograd.function import once_differentiable

from tabpack_experimental.fixed_slot_matrix import (
    RectangularFixedSlotPlan,
    _bias_gradient,
    _rectangular_dw_db,
    active_members,
)
from tabpack_experimental.grouped_gemm import dropout_scale

EPILOGUES = ('separate', 'relu', 'relu_dropout')


@triton.jit(
    do_not_specialize=['SIZE', 'COLS'],
    do_not_specialize_on_alignment=['SIZE', 'COLS'],
)
def _block_pointwise(
    X,
    Z,
    Y,
    DerivativeMask,
    CarryGrad,
    Mask,
    Keep,
    Seed,
    SIZE,
    COLS,
    ALL: tl.constexpr,
    CARRY: tl.constexpr,
    RELU: tl.constexpr,
    DROPOUT: tl.constexpr,
    RANDOM: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = j < SIZE
    if ALL:
        active = tl.full((BLOCK,), True, tl.int1)
    else:
        active = tl.load(Mask + j % COLS, valid, 0) != 0
    if MODE == 'carry':
        v = tl.load(X + j, valid & ~active, 0)
        tl.store(Y + j, v, valid & ~active)
    else:
        if DROPOUT:
            q = tl.load(Keep + j % COLS, valid & active, 1)
            keep, scale = dropout_scale(q, j, Seed if RANDOM else None)
        if MODE == 'forward':
            v = tl.load(Z + j, valid & active, 0).to(tl.float32)
            if RELU:
                if DerivativeMask is not None:
                    tl.store(DerivativeMask + j, active & (v > 0), valid)
                v = tl.maximum(v, 0)
        else:
            dy = tl.load(X + j, valid, 0)
            if CarryGrad is not None:
                # The dX GEMM writes only participating columns.
                tl.store(CarryGrad + j, dy, valid & ~active)
            v = dy.to(tl.float32)
            if RELU:
                z = tl.load(Z + j, valid & active, 0)
                v = tl.where(z > 0, v, 0)
        if DROPOUT:
            v = tl.where(keep, v * scale, 0)
        if MODE == 'forward' and CARRY:
            carry = tl.load(X + j, valid & ~active, 0).to(tl.float32)
            v = tl.where(active, v, carry)
        else:
            v = tl.where(active, v, 0)
        tl.store(Y + j, v, valid)


_GRAD_ZERO_BLOCK = 2048


@triton.jit
def _zero_unwritten_gradients(DW, DB, Tasks, BLOCK: tl.constexpr):
    task = Tasks + tl.program_id(0) * 3
    is_bias = tl.load(task)
    start = tl.load(task + 1)
    count = tl.load(task + 2)
    j = tl.arange(0, BLOCK)
    if is_bias:
        if DB is not None:
            tl.store(DB + start + j, 0, j < count)
    else:
        if DW is not None:
            tl.store(DW + start + j, 0, j < count)


def _gradient_zero_tasks(shapes, selected, device):
    tasks = []
    wo = bo = 0
    participants = set(selected)
    for i, (h, d) in enumerate(shapes):
        size = h * d
        if i not in participants:
            for is_bias, offset, length in ((0, wo, size), (1, bo, h)):
                tasks.extend(
                    (is_bias, offset + start, min(_GRAD_ZERO_BLOCK, length - start))
                    for start in range(0, length, _GRAD_ZERO_BLOCK)
                )
        wo += size
        bo += h
    return torch.tensor(tasks, dtype=torch.int64, device=device) if tasks else None


class _SquareGemm:
    def __init__(self, widths, batch, layout, participating, device, tile, slot_index):
        from tabpack_experimental.active_fixed_slot import ActiveSlotPlan

        self.plan = ActiveSlotPlan(
            widths, batch, layout, participating, device, tile, slot_index
        )
        self.inputs = self.outputs = self.plan.stride
        self.bias_size = self.plan.bias_size
        self.weight_size = self.plan.weight_size
        self.batch = batch
        self.participating = participating

    def forward(
        self,
        x,
        weight,
        bias,
        out,
        *,
        relu_mask=None,
        relu=False,
        dropout_keep=None,
        dropout_seed=None,
    ):
        from tabpack_experimental.active_fixed_slot import active_slot_mm

        p = self.plan
        if len(p.forward_tasks):
            active_slot_mm[(len(p.forward_tasks),)](
                x,
                weight,
                bias,
                out,
                p.descriptors,
                p.forward_tasks,
                p.stride,
                p.batch,
                p.tile,
                p.tile,
                32,
                relu_mask,
                dropout_keep,
                dropout_seed,
                relu or relu_mask is not None,
                num_warps=4,
            )

    def backward(self, dz, x, weight, dx, dw, db):
        from tabpack_experimental.active_fixed_slot import (
            active_slot_db,
            active_slot_dw,
            active_slot_dx,
        )

        p = self.plan
        if dx is not None and len(p.forward_tasks):
            active_slot_dx[(len(p.forward_tasks),)](
                dz,
                weight,
                dx,
                p.descriptors,
                p.forward_tasks,
                p.stride,
                p.batch,
                p.tile,
                p.tile,
                32,
                num_warps=4,
            )
        if dw is not None and len(p.weight_tasks):
            active_slot_dw[(len(p.weight_tasks),)](
                dz,
                x,
                dw,
                db,
                p.descriptors,
                p.weight_tasks,
                p.stride,
                p.batch,
                p.tile,
                p.tile,
                32,
                num_warps=4,
            )
        elif db is not None and len(p.bias_tasks):
            active_slot_db[(len(p.bias_tasks),)](
                dz,
                db,
                p.descriptors,
                p.bias_tasks,
                p.stride,
                p.batch,
                128,
                32,
                num_warps=4,
            )


class _RectangularGemm:
    def __init__(self, shapes, batch, active, device, tile, *, member_major):
        self.plan = RectangularFixedSlotPlan(
            shapes, batch, active, device=device, tile=tile, member_major=member_major
        )
        for name in ('inputs', 'outputs', 'weight_size', 'bias_size', 'batch'):
            setattr(self, name, getattr(self.plan, name))

    def forward(self, x, weight, bias, out, **epilogue):
        self.plan.forward.run(x, weight, out, bias=bias, **epilogue)

    def backward(self, dz, x, weight, dx, dw, db):
        p = self.plan
        if dx is not None:
            p.input_grad.run(dz, weight, dx)
        if dw is not None and db is not None:
            g = p.weight_grad
            if len(g.tasks):
                _rectangular_dw_db[(len(g.tasks),)](
                    dz, x, dw, db, g.descriptors, g.tasks, *g.tile, num_warps=4
                )
        elif dw is not None:
            p.weight_grad.run(dz, x, dw, round_output=True)
        elif db is not None and len(p.bias_tasks):
            _bias_gradient[(len(p.bias_tasks),)](
                dz, db, p.forward.descriptors, p.bias_tasks, 128, 32, num_warps=4
            )


@dataclass(frozen=True)
class _BlockPlan:
    gemm: object
    mask: torch.Tensor
    keep: torch.Tensor
    all_participating: bool
    carry: bool
    has_dropout: bool
    stochastic: bool
    gradient_zero_tasks: torch.Tensor | None
    epilogue: str

    @property
    def inputs(self):
        return self.gemm.inputs

    @property
    def outputs(self):
        return self.gemm.outputs

    def pointwise(
        self,
        x,
        z,
        out,
        mode,
        activation,
        dropout=False,
        seed=None,
        derivative_mask=None,
        carry_grad=None,
    ):
        if out.numel():
            _block_pointwise[(triton.cdiv(out.numel(), 1024),)](
                x,
                z,
                out,
                derivative_mask,
                carry_grad,
                self.mask,
                self.keep,
                seed,
                out.numel(),
                self.outputs,
                self.all_participating,
                self.carry,
                activation == 'relu',
                dropout,
                dropout and self.stochastic,
                mode,
                1024,
            )


class _GroupedLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, seed, plan, activation, dropout, save_mask):
        g = plan.gemm
        out = x.new_empty((g.batch, g.outputs))
        preactivation = (
            torch.empty_like(out, dtype=torch.bool)
            if activation == 'relu' and save_mask
            else None
        )
        if plan.epilogue == 'separate':
            linear = torch.empty_like(out)
            g.forward(x, weight, bias, linear)
            plan.pointwise(
                x, linear, out, 'forward', activation, dropout, seed, preactivation
            )
        else:
            fused_dropout = dropout and plan.epilogue == 'relu_dropout'
            g.forward(
                x,
                weight,
                bias,
                out,
                relu_mask=preactivation,
                relu=activation == 'relu',
                dropout_keep=plan.keep if fused_dropout else None,
                dropout_seed=seed if fused_dropout and plan.stochastic else None,
            )
            if dropout and not fused_dropout:
                plan.pointwise(x, out, out, 'forward', 'identity', dropout, seed)
            elif not plan.all_participating:
                plan.pointwise(x, None, out, 'carry', 'identity')
        ctx.save_for_backward(x, weight, preactivation, seed, plan.keep)
        ctx.plan, ctx.activation, ctx.dropout = plan, activation, dropout
        ctx.bias_dtype = bias.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, preactivation, seed, _keep = ctx.saved_tensors
        plan, g = ctx.plan, ctx.plan.gemm
        dy = grad.contiguous()
        dz = torch.empty_like(dy)
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        plan.pointwise(
            dy,
            preactivation,
            dz,
            'backward',
            ctx.activation,
            ctx.dropout,
            seed,
            carry_grad=dx if plan.carry and not plan.all_participating else None,
        )
        # Active tiles overwrite their slots. Dense autograd gradients still need
        # zeros in every slot the layer did not execute.
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        db = (
            x.new_empty((g.bias_size,), dtype=ctx.bias_dtype)
            if ctx.needs_input_grad[2]
            else None
        )
        g.backward(dz, x, weight, dx, dw, db)
        tasks = plan.gradient_zero_tasks
        if tasks is not None and (dw is not None or db is not None):
            _zero_unwritten_gradients[(len(tasks),)](dw, db, tasks, _GRAD_ZERO_BLOCK)
        return dx, dw, db, None, None, None, None, None


class GroupedMLPBlock(nn.Module):
    """Stable parameters and routed batch-major activations for one MLP block.

    Widths are specified in (input, output) order through separate arguments.
    slot_ids lists the original candidate IDs with permanent parameter storage.
    Square blocks carry nonparticipating columns through unchanged. Rectangular
    blocks transform all routed members.
    ReLU and identity activation share packed dropout and first-order backward.
    """

    def __init__(
        self,
        input_widths,
        output_widths,
        *,
        activation='relu',
        dropout=0.0,
        device='cuda',
        dtype=torch.float32,
        tile=64,
        cache_size=32,
        epilogue='separate',
        slot_ids=None,
    ):
        super().__init__()
        self.input_widths = tuple(map(int, input_widths))
        self.output_widths = tuple(map(int, output_widths))
        n = len(self.input_widths)
        if (
            not n
            or len(self.output_widths) != n
            or min(self.input_widths + self.output_widths) < 1
        ):
            raise ValueError('Expected one positive input/output width per candidate')
        self.shapes = tuple(zip(self.output_widths, self.input_widths))
        self.widths = self.output_widths
        self.square = self.input_widths == self.output_widths
        # Activations use global candidate IDs. Parameter and optimizer slots
        # are dense in the original order of candidates that own this layer.
        self.slot_ids = active_members(slot_ids, n)
        if self.slot_ids != tuple(sorted(self.slot_ids)):
            raise ValueError('Parameter slots must follow original candidate order')
        self.slot_index = {i: j for j, i in enumerate(self.slot_ids)}
        self.parameter_shapes = tuple(self.shapes[i] for i in self.slot_ids)
        if epilogue not in EPILOGUES:
            raise ValueError('Expected a separate, relu or relu_dropout epilogue')
        self.activation = activation
        self.epilogue = epilogue
        self.dropout = (
            (float(dropout),) * n
            if isinstance(dropout, (int, float))
            else tuple(map(float, dropout))
        )
        if (
            activation not in ('relu', 'identity')
            or len(self.dropout) != n
            or any(not 0 <= p <= 1 for p in self.dropout)
            or tile not in (32, 64)
            or cache_size < 1
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError('Invalid activation, dropout, tile, cache size or dtype')
        self.tile, self.cache_size = tile, cache_size
        self.stochastic = any(0 < p < 1 for p in self.dropout)
        self.has_dropout = any(p > 0 for p in self.dropout)
        self.weight = nn.Parameter(
            torch.empty(
                sum(h * d for h, d in self.parameter_shapes), device=device, dtype=dtype
            )
        )
        self.bias = nn.Parameter(
            torch.zeros(
                sum(h for h, _ in self.parameter_shapes), device=device, dtype=dtype
            )
        )
        with torch.no_grad():
            off = 0
            for h, d in self.parameter_shapes:
                self.weight[off : off + h * d].normal_(std=math.sqrt(2 / d))
                off += h * d
        self._plans = OrderedDict()

    def replace_slots(self, ids, weight, bias):
        """Install a permanent subset after the optimizer state has been copied."""
        self.slot_ids = ids
        self.slot_index = {i: j for j, i in enumerate(ids)}
        self.parameter_shapes = tuple(self.shapes[i] for i in ids)
        self.weight, self.bias = weight, bias
        self._plans.clear()

    def participants(self, active):
        return tuple(i for i in active if i in self.slot_index)

    def prepare(self, batch, active=None, participating=None, *, member_major=False):
        active = active_members(active, len(self.shapes))
        selected = (
            self.participants(active)
            if participating is None
            else active_members(participating, len(self.shapes))
        )
        if any(i not in active for i in selected):
            raise ValueError(
                'Participating candidates must belong to the active layout'
            )
        if any(i not in self.slot_index for i in selected):
            raise ValueError('Participating candidate has no parameter slot')
        if not self.square and set(selected) != set(active):
            raise ValueError('Rectangular blocks must transform every active candidate')
        if batch < 1:
            raise ValueError('Expected a positive batch size')
        if member_major and self.square:
            raise ValueError('Member-major input requires a rectangular layer')
        key = (batch, active, selected, self.weight.device, self.tile, member_major)
        if key not in self._plans:
            layout = active
            with torch.inference_mode(False):
                if self.square:
                    gemm = _SquareGemm(
                        self.widths,
                        batch,
                        layout,
                        selected,
                        self.weight.device,
                        self.tile,
                        self.slot_index,
                    )
                else:
                    gemm = _RectangularGemm(
                        self.parameter_shapes,
                        batch,
                        tuple(self.slot_index[i] for i in active),
                        self.weight.device,
                        (self.tile, self.tile, 32),
                        member_major=member_major,
                    )
                mask = torch.tensor(
                    [
                        i in selected
                        for i in layout
                        for _ in range(self.output_widths[i])
                    ],
                    dtype=torch.uint8,
                    device=self.weight.device,
                )
                keep = torch.tensor(
                    [
                        1 - self.dropout[i]
                        for i in layout
                        for _ in range(self.output_widths[i])
                    ],
                    dtype=torch.float32,
                    device=self.weight.device,
                )
                plan = _BlockPlan(
                    gemm,
                    mask,
                    keep,
                    len(selected) == len(layout),
                    self.square,
                    any(self.dropout[i] > 0 for i in selected),
                    any(0 < self.dropout[i] < 1 for i in selected),
                    _gradient_zero_tasks(
                        self.parameter_shapes,
                        (self.slot_index[i] for i in selected),
                        self.weight.device,
                    ),
                    self.epilogue,
                )
            self._plans[key] = plan
            if len(self._plans) > self.cache_size:
                self._plans.popitem(last=False)
        self._plans.move_to_end(key)
        return self._plans[key]

    def forward(self, x, active=None, seed=None, *, participating=None):
        if (
            x.ndim not in (2, 3)
            or not x.is_contiguous()
            or x.device.type != 'cuda'
            or x.device != self.weight.device
            or x.dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError('Expected contiguous CUDA FP16/BF16 activations')
        member_major = x.ndim == 3
        if member_major:
            active = active_members(active, len(self.shapes))
            if len(active) != x.size(0) or any(
                self.input_widths[i] != x.size(2) for i in active
            ):
                raise ValueError('Direct input does not match the routed members')
        plan = self.prepare(
            x.size(-2), active, participating, member_major=member_major
        )
        if not member_major and x.shape[1] != plan.inputs:
            raise ValueError('Input width does not match the routed layout')
        dropout = self.training and plan.has_dropout
        if dropout and plan.stochastic and seed is None:
            seed = torch.randint(2**63 - 1, (), device=x.device, dtype=torch.int64)
        if seed is not None and (
            seed.device != x.device or seed.dtype != torch.int64 or seed.numel() != 1
        ):
            raise ValueError('Expected a scalar int64 seed on the activation device')
        weight = self.weight
        # Keep the full-pack cast fast path. Mixed-depth blocks cast in the
        # GEMM so they do not allocate an extra weight buffer for each layer.
        if plan.gradient_zero_tasks is None and len(self.slot_ids) == len(self.shapes):
            weight = weight.to(x.dtype)
        return _GroupedLayer.apply(
            x,
            weight,
            self.bias,
            seed,
            plan,
            self.activation,
            dropout,
            torch.is_grad_enabled(),
        )
