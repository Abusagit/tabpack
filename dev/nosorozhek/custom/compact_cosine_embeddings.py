"""Cosine embeddings with physically compact parameters and output activations."""

import torch

from tabpackage import nn

from .compact_parameters import (
    CompactParameterModule,
    pack_size,
    parameter_layout,
    set_parameter_rows,
)
from .kernels.compact_layout import CompactActivation, MatrixLayout
from .kernels.cosine_embeddings import compact_cosine
from .triton_cosine_embeddings import TritonCosineEmbeddingsPack


class CompactCosineEmbeddingsPack(CompactParameterModule, TritonCosineEmbeddingsPack):
    _parameter_names = (
        'weight',
        'bias',
        'elementwise_affine_weight',
        'elementwise_affine_bias',
    )

    def compact_parameters(self):
        self._max_embedding = self.max_d_embedding
        self._num_features = self.weight.shape[-2]
        self._pack_compact_parameters(alignment=1)
        self._output_layouts = {}

    @property
    def pack_size(self):
        return pack_size(self.weight)

    @property
    def max_d_embedding(self):
        return (
            self._max_embedding
            if parameter_layout(self.weight) is not None
            else super().max_d_embedding
        )

    def get_output_shape(self):
        if parameter_layout(self.weight) is None:
            return super().get_output_shape()
        return torch.Size((self._num_features, self.max_d_embedding))

    def _compact_shapes(self, name):
        sizes = (
            self.d_embedding.tolist()
            if self.d_embedding is not None
            else [self.max_d_embedding] * self.pack_size
        )
        subtract = int(name in ('weight', 'bias'))
        return tuple((self._num_features, size - subtract) for size in sizes)

    def _dense_shape(self, name):
        return (
            self._num_features,
            self.max_d_embedding - int(name in ('weight', 'bias')),
        )

    def reset_parameters(self, *, pack_idx=None):
        if parameter_layout(self.weight) is None:
            return super().reset_parameters(pack_idx=pack_idx)
        if pack_idx is not None:
            nn.check_pack_idx(pack_idx, self.pack_size)
        indices = (
            list(range(self.pack_size))
            if pack_idx is None
            else [i % self.pack_size for i in pack_idx.tolist()]
        )
        with torch.no_grad():
            for name in self._parameter_names:
                p = getattr(self, name)
                cols = self.max_d_embedding - int(name in ('weight', 'bias'))
                source = p.new_zeros((len(indices), self._num_features, cols))
                if name == 'weight':
                    torch.nn.init.trunc_normal_(source, a=-3.0, b=3.0)
                    scale = self.init_scale
                    if not isinstance(scale, (float, int)):
                        scale = nn._get_tensor_pack(scale, pack_idx)[:, None, None]
                    source *= scale
                setattr(
                    self,
                    name,
                    set_parameter_rows(p, self._compact_shapes(name), indices, source),
                )

    @torch.compiler.disable
    @torch.inference_mode(False)
    def _output_layout(self, shapes, device):
        key = (tuple(shapes), device)
        layout = self._output_layouts.get(key)
        if layout is None:
            if len(self._output_layouts) >= 32:
                self._output_layouts.clear()
            self._output_layouts[key] = layout = MatrixLayout(shapes, device)
        return layout

    @torch.compiler.disable
    def forward_compact(self, x, cat=None, pack_idx=None, *, packed=False):
        if x.ndim != 3 or x.shape[-1] != self._num_features:
            raise ValueError(
                'The input must have shape (pack_size, batch_size, n_features)'
            )
        if pack_idx is not None:
            nn.check_pack_idx(pack_idx, self.pack_size)
        if cat is None:
            cat = x.new_empty((*x.shape[:2], 0))
        if cat.ndim != 3 or cat.shape[:2] != x.shape[:2]:
            raise ValueError(
                'Categorical input must match the numerical pack and batch'
            )
        parameters = [getattr(self, name) for name in self._parameter_names]
        freq_layout, affine_layout = (
            parameter_layout(self.weight),
            parameter_layout(self.elementwise_affine_weight),
        )
        sizes = nn._get_tensor_pack(self.d_embedding, pack_idx)
        if pack_idx is not None:
            indices = [i % self.pack_size for i in pack_idx.tolist()]
            parameters = [parameter_layout(p).gather(p, indices) for p in parameters]
            freq_layout, affine_layout = (
                MatrixLayout(
                    tuple(layout.shapes[i] for i in indices), x.device, alignment=1
                )
                for layout in (freq_layout, affine_layout)
            )
        if x.shape[0] != affine_layout.count:
            raise ValueError('The input pack size must match the selected parameters')
        if sizes is None:
            sizes = torch.full(
                (x.shape[0],), self.max_d_embedding, device=x.device, dtype=torch.int32
            )
        shape = (
            *x.shape[:2],
            self._num_features * self.max_d_embedding + cat.shape[-1],
        )
        output_shapes = [
            (x.shape[1], self._num_features * d + cat.shape[-1])
            for _, d in affine_layout.shapes
        ]
        output_layout = self._output_layout(output_shapes, x.device)
        if not x.shape[0]:
            return x.new_empty(shape)
        data = compact_cosine(
            x, *parameters, sizes, cat, (freq_layout, affine_layout, output_layout)
        )
        activation = CompactActivation(data, output_layout, shape)
        return activation if packed else activation.dense()

    def forward(self, x, pack_idx=None, *, cat=None, flat=False):
        if flat:
            return self.forward_compact(x, cat, pack_idx, packed=True)
        if cat is not None:
            raise ValueError('Categorical representations require flat=True')
        weight, bias, scale, shift = (
            self._dense(name, pack_idx) for name in self._parameter_names
        )
        angles = torch.addcmul(
            (bias * (2 * torch.pi)).unsqueeze(1),
            (weight * (2 * torch.pi)).unsqueeze(1),
            x[..., None],
        )
        values = torch.cat((x[..., None], angles.cos()), dim=-1)
        return torch.addcmul(shift.unsqueeze(1), scale.unsqueeze(1), values)
