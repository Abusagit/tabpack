"""Linear packs with physically compact parameters and GEMM operands."""

import torch

from tabpackage import nn

from .compact_parameters import (
    CompactParameterModule,
    pack_size,
    parameter_layout,
    set_parameter_rows,
)
from .kernels.compact_layout import CompactActivation, MatrixLayout, PackData, sum_bias
from .kernels.grouped_gemm import CompactGemm
from .kernels.utils import resolve_matmul_dtypes


class _LinearGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, layout):
        x_table, out_layout, weight_table, bias_table, forward, back_x, back_w = layout
        out = x.new_zeros(out_layout.numel)
        forward(
            x,
            weight,
            out,
            x_table,
            weight_table,
            out_layout.table,
            transpose_b=True,
            bias=bias,
            bias_layout=bias_table,
        )
        ctx.save_for_backward(x, weight, bias)
        ctx.layout = (x_table, out_layout, weight_table, bias_table, back_x, back_w)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias = ctx.saved_tensors
        x_table, out_layout, weight_table, bias_table, back_x, back_w = ctx.layout
        grad_x = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.zeros_like(x)
            back_x(
                grad,
                weight,
                grad_x,
                out_layout.table,
                weight_table,
                x_table,
            )
        if ctx.needs_input_grad[1]:
            grad_weight = torch.zeros_like(weight)
            back_w(
                grad,
                x,
                grad_weight,
                out_layout.table,
                x_table,
                weight_table,
                transpose_a=True,
            )
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = sum_bias(grad, out_layout, bias_table, bias.numel())
        return grad_x, grad_weight, grad_bias, None


class CompactGroupedLinearPack(CompactParameterModule, nn.LinearPack):
    enable_dense_input_optimization = False
    block_m = 64
    block_n = 64
    block_k = 64
    num_warps = 4
    num_stages = 2

    def compact_parameters(self):
        self._compact_max_in = self.max_in_features
        self._compact_max_out = self.max_out_features
        self._pack_compact_parameters(alignment=8)
        self._compact_linear_layouts = {}

    @property
    def max_in_features(self):
        if parameter_layout(self.weight) is not None:
            return self._compact_max_in
        return super().max_in_features

    @property
    def max_out_features(self):
        if parameter_layout(self.weight) is not None:
            return self._compact_max_out
        return super().max_out_features

    @property
    def pack_size(self):
        return pack_size(self.weight)

    def _weight_shapes(self):
        inputs = (
            self.in_features.tolist()
            if self.enable_dense_input_optimization and self.in_features is not None
            else [self.max_in_features] * self.pack_size
        )
        return tuple(zip(self._output_sizes(), inputs))

    def _output_sizes(self):
        return (
            self.out_features.tolist()
            if self.out_features is not None
            else [self.max_out_features] * self.pack_size
        )

    def _bias_shapes(self):
        return tuple((1, rows) for rows in self._output_sizes())

    def _compact_shapes(self, name):
        return self._bias_shapes() if name == 'bias' else self._weight_shapes()

    def _dense_shape(self, name):
        return (
            (self.max_out_features,)
            if name == 'bias'
            else (self.max_out_features, self.max_in_features)
        )

    def reset_parameters(self, *, pack_idx=None):
        if parameter_layout(self.weight) is None:
            super().reset_parameters(pack_idx=pack_idx)
            return
        if pack_idx is not None:
            nn.check_pack_idx(pack_idx, self.pack_size)
        indices = (
            list(range(self.pack_size))
            if pack_idx is None
            else [i % self.pack_size for i in pack_idx.tolist()]
        )
        with torch.no_grad():
            scale = (
                self.max_in_features**-0.5
                if self.in_features is None
                else nn._get_tensor_pack(self.in_features, pack_idx).float().rsqrt()
            )
            for name, shape, is_bias in (
                ('weight', (self.max_out_features, self.max_in_features), False),
                ('bias', (self.max_out_features,), True),
            ):
                p = getattr(self, name)
                if p is None:
                    continue
                dense = p.new_empty((len(indices), *shape))
                if isinstance(scale, float):
                    dense.uniform_(-scale, scale)
                else:
                    width = scale.view(-1, *([1] * len(shape)))
                    dense = torch.lerp(-width, width, dense.uniform_()).to(p.dtype)
                setattr(
                    self,
                    name,
                    set_parameter_rows(
                        p,
                        self._compact_shapes(name),
                        indices,
                        dense[:, None] if is_bias else dense,
                    ),
                )

    @torch.compiler.disable
    @torch.inference_mode(False)
    def _parameter_layouts(self):
        layouts = parameter_layout(self.weight), parameter_layout(self.bias)
        if getattr(self, '_cached_parameter_layouts', None) != layouts:
            self._compact_linear_layouts.clear()
            self._cached_parameter_layouts = layouts
        return layouts

    def _dense_parameters(self, pack_idx=None):
        weight = self._dense('weight', pack_idx)
        bias = None if self.bias is None else self._dense('bias', pack_idx)
        return weight, bias

    def _torch_forward(self, x, pack_idx):
        weight, bias = self._dense_parameters(pack_idx)
        return (
            torch.bmm(x, weight.transpose(-2, -1))
            if bias is None
            else torch.baddbmm(bias.unsqueeze(1), x, weight.transpose(-2, -1))
        )

    @torch.compiler.disable
    @torch.inference_mode(False)
    def _layout(self, batch_size, pack_idx, input_layout, input_idx):
        weight_layout, bias_layout = self._parameter_layouts()
        key = (
            batch_size,
            input_layout,
            self._index_key(pack_idx),
            self._index_key(input_idx),
        )
        cached = self._compact_linear_layouts.get(key)
        if cached is not None:
            return cached
        if len(self._compact_linear_layouts) >= 32:
            self._compact_linear_layouts.clear()
        weights = weight_layout.shapes
        if pack_idx is None:
            w_table = weight_layout.table
            b_table = None if bias_layout is None else bias_layout.table
        else:
            indices = tuple(i % self.pack_size for i in pack_idx.tolist())
            if len(set(indices)) != len(indices):
                return None
            weights = tuple(weights[i] for i in indices)
            selector = torch.tensor(
                indices, device=self.weight.device, dtype=torch.long
            )
            w_table = weight_layout.select(selector)
            b_table = None if bias_layout is None else bias_layout.select(selector)
        device = self.weight.device
        x_shapes = [(batch_size, k) for _, k in weights]
        if input_layout is None:
            x_layout = MatrixLayout(x_shapes, device)
            x_table = x_layout.table
        else:
            x_layout = input_layout
            shapes = (
                x_layout.shapes
                if input_idx is None
                else tuple(x_layout.shapes[i] for i in input_idx.tolist())
            )
            if tuple(x_shapes) != shapes:
                return None
            x_table = (
                x_layout.table if input_idx is None else x_layout.select(input_idx)
            )
        out_layout = MatrixLayout([(batch_size, n) for n, _ in weights], device)
        block_m, block_n = self.block_m, self.block_n
        fw = CompactGemm(
            [(batch_size, n, k) for n, k in weights], device, block_m, block_n
        )
        dx = CompactGemm(
            [(batch_size, k, n) for n, k in weights], device, block_m, block_n
        )
        dw = CompactGemm(
            [(n, k, batch_size) for n, k in weights], device, block_m, block_n
        )
        cached = x_layout, (x_table, out_layout, w_table, b_table, fw, dx, dw)
        self._compact_linear_layouts[key] = cached
        return cached

    @staticmethod
    def _index_key(index):
        if index is None:
            return None
        if index.is_inference():
            return tuple(index.tolist())
        return index, index._version

    def forward(self, x, pack_idx=None, *, input_idx=None, compact_output=False):
        input_layout = x.layout if isinstance(x, CompactActivation) else None
        x_data = x.data if input_layout is not None else x
        if not x_data.is_cuda or x.shape[0] == 0:
            return self._torch_forward(
                x.dense() if input_layout is not None else x, pack_idx
            )
        layout = self._layout(x.shape[1], pack_idx, input_layout, input_idx)
        if layout is None:
            dense = x.dense() if input_layout is not None else x
            if input_idx is not None:
                dense = dense.index_select(0, input_idx)
            return self._torch_forward(dense, pack_idx)
        x_layout, gemms = layout
        dtype, _, _ = resolve_matmul_dtypes(x_data, self.weight, autocast=True)
        data = (
            x_data.to(dtype)
            if input_layout is not None
            else PackData.apply(x, x_layout, dtype)
        )
        bias = None if self.bias is None else self.bias.to(dtype)
        out = _LinearGemm.apply(data, self.weight.to(dtype), bias, gemms)
        out_layout = gemms[1]
        activation = CompactActivation(
            out, out_layout, (out_layout.count, x.shape[1], self.max_out_features)
        )
        return activation if compact_output else activation.dense()
