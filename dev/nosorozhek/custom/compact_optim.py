"""Muon and AdamW updates over compact LinearPack parameter storage."""

import torch
import triton
import triton.language as tl

from .compact_parameters import parameter_layout
from .kernels.compact_layout import COPY_BLOCK, matrix_fields
from .kernels.compact_muon import CompactNewtonSchulz
from .kernels.gram_newton_schulz import GramNewtonSchulz, ReplayGram
from .triton_muon import TritonMuonAdamWPack


@triton.jit
def _value(value, model, POINTER: tl.constexpr):
    if POINTER:
        return tl.load(value + model)
    else:
        return value


@triton.jit
def _step(
    parameter,
    grad,
    first,
    second,
    update,
    table,
    lr,
    wd,
    beta1,
    beta2,
    eps,
    correction1,
    correction2,
    scale,
    KIND: tl.constexpr,
    NESTEROV: tl.constexpr,
    BLOCK: tl.constexpr,
    PTRS: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    model = tl.program_id(1)
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols, stride, offset = matrix_fields(table, model, ALIGNED)
    if ALIGNED:
        active = (local // stride < rows) & (local % stride < cols)
    else:
        active = local < rows * cols
    at = offset + local
    lr_i = _value(lr, model, PTRS[0])
    p = tl.load(parameter + at, active, 0).to(tl.float32)
    if KIND == 'muon-apply':
        direction = tl.load(update + at, active, 0).to(tl.float32)
        p -= lr_i * _value(scale, model, PTRS[7]) * direction
    else:
        g = tl.load(grad + at, active, 0).to(tl.float32)
        m = tl.load(first + at, active, 0).to(tl.float32)
        b1 = _value(beta1, model, PTRS[2])
        m = b1 * m + (1.0 - b1) * g
        tl.store(first + at, m, active)
        p *= 1.0 - lr_i * _value(wd, model, PTRS[1])
        if KIND == 'muon-prepare':
            direction = (1.0 - b1) * g + b1 * m if NESTEROV else m
            tl.store(update + at, direction, active)
        elif KIND == 'adamw':
            v = tl.load(second + at, active, 0).to(tl.float32)
            b2 = _value(beta2, model, PTRS[3])
            v = b2 * v + (1.0 - b2) * g * g
            tl.store(second + at, v, active)
            d = tl.sqrt(v) / _value(correction2, model, PTRS[6]) + _value(
                eps, model, PTRS[4]
            )
            p -= lr_i / _value(correction1, model, PTRS[5]) * m / d
    tl.store(parameter + at, p, active)


def _launch_step(kind, layout, p, grad, first, second, update, *values, nesterov=False):
    if not layout.numel:
        return
    _step[layout.grid](
        p,
        grad,
        first,
        second,
        update,
        layout.table,
        *values,
        KIND=kind,
        NESTEROV=nesterov,
        BLOCK=COPY_BLOCK,
        PTRS=tuple(isinstance(v, torch.Tensor) for v in values),
        ALIGNED=layout.alignment == 8,
        enable_fp_fusion=False,
    )


class CompactMuonPack(TritonMuonAdamWPack):
    def __init__(self, *args, **kwargs):
        self._compact_plans = {}
        super().__init__(*args, **kwargs)

    def replace(self, *, module, **kwargs):
        replacements = {}
        for parameter in module.parameters():
            previous = getattr(parameter, '_compact_previous', None)
            if previous is not None:
                old = previous()
                if old is not None:
                    replacements[old] = parameter
                del parameter._compact_previous
        for group in self.param_groups:
            for i, old in enumerate(group['params']):
                parameter = replacements.get(old)
                if parameter is not None:
                    group['params'][i] = parameter
                    if old in self.state:
                        self.state[parameter] = self.state.pop(old)
        super().replace(module=module, **kwargs)
        self._compact_plans.clear()

    def _step_muon(self, group):
        (p,) = group['params']
        if parameter_layout(p) is None:
            return super()._step_muon(group)
        if p.grad is None:
            return

        state = self.state[p]
        if not state:
            state['matrix_shapes'] = parameter_layout(p).shapes
            state['muon_momentum_buffer'] = torch.zeros_like(p)

        module = next(m for m in self._muon_modules if m.weight is p)
        layout, _ = module._parameter_layouts()
        update = p.grad if self._allow_inplace_grad_mutation else torch.zeros_like(p)
        _launch_step(
            'muon-prepare',
            layout,
            p,
            p.grad,
            state['muon_momentum_buffer'],
            None,
            update,
            group['muon_lr'],
            group['weight_decay'],
            group['muon_momentum'],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            nesterov=group['muon_nesterov'],
        )

        steps = group['muon_newton_schulz_steps']
        options = (
            self.block_m,
            self.block_n,
            self.block_k,
            self.num_warps,
            self.num_stages,
        )
        cached = self._compact_plans.get(module)
        if cached is None or cached[0] is not layout:
            cached = self._compact_plans[module] = (
                layout,
                CompactNewtonSchulz(module, options),
            )
        orthogonal = cached[1](
            update,
            steps,
            gram=issubclass(self._plan_type, GramNewtonSchulz),
            replay=self._plan_type is ReplayGram,
        )

        scale = group['muon_update_scale']
        if scale is None:
            scale = max(1, module.max_out_features / module.max_in_features) ** 0.5
        _launch_step(
            'muon-apply',
            layout,
            p,
            None,
            None,
            None,
            orthogonal,
            group['muon_lr'],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            scale,
        )

    def _step_adamw(self, group):
        padded = []
        for p in group['params']:
            if parameter_layout(p) is not None:
                if p.grad is not None:
                    self._step_compact_adamw(p, group)
            else:
                padded.append(p)
        if padded:
            super()._step_adamw({**group, 'params': padded})

    def _step_compact_adamw(self, p, group):
        state = self.state[p]
        if not state:
            state.update(
                matrix_shapes=parameter_layout(p).shapes,
                step=(
                    torch.zeros(
                        len(parameter_layout(p).shapes),
                        device=p.device,
                        dtype=torch.int64,
                    )
                    if self._support_replacement
                    else 0
                ),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.zeros_like(p),
            )
        state['step'] += 1
        layout = parameter_layout(p)
        b1, b2 = group['adamw_beta1'], group['adamw_beta2']
        c1 = 1 - b1 ** state['step']
        c2 = (1 - b2 ** state['step']) ** 0.5
        _launch_step(
            'adamw',
            layout,
            p,
            p.grad,
            state['exp_avg'],
            state['exp_avg_sq'],
            None,
            group['adamw_lr'],
            group['weight_decay'],
            b1,
            b2,
            group['adamw_eps'],
            c1,
            c2,
            0.0,
        )
