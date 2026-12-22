"""Cosine representations with a contiguous valid input prefix."""

from __future__ import annotations

import torch
from torch import Tensor

from tabpackage import nn

from .kernels.cosine_embeddings import compact_cosine


class TritonCosineEmbeddingsPack(nn.CosineEmbeddingsPack):
    def forward_compact(
        self, x: Tensor, cat: Tensor | None = None, pack_idx: Tensor | None = None
    ) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.weight.shape[-2]:
            raise ValueError(
                'The input must have shape (pack_size, batch_size, n_features)'
            )
        if pack_idx is not None:
            nn.check_pack_idx(pack_idx, self.pack_size)
        weight, bias, scale, shift, sizes = (
            nn._get_tensor_pack(t, pack_idx)
            for t in (
                self.weight,
                self.bias,
                self.elementwise_affine_weight,
                self.elementwise_affine_bias,
                self.d_embedding,
            )
        )
        if x.shape[0] != weight.shape[0]:
            raise ValueError('The input pack size must match the selected parameters')
        if sizes is None:
            sizes = torch.full(
                (x.shape[0],), self.max_d_embedding, dtype=torch.int32, device=x.device
            )
        if cat is None:
            cat = x.new_empty((*x.shape[:2], 0))
        if cat.ndim != 3 or cat.shape[:2] != x.shape[:2]:
            raise ValueError(
                'Categorical input must match the numerical pack and batch'
            )
        return compact_cosine(
            x,
            weight.contiguous(),
            bias.contiguous(),
            scale.contiguous(),
            shift.contiguous(),
            sizes,
            cat,
        )

    def forward(
        self,
        x: Tensor,
        pack_idx: Tensor | None = None,
        *,
        cat: Tensor | None = None,
        flat: bool = False,
    ) -> Tensor:
        if flat:
            return self.forward_compact(x, cat, pack_idx)
        if cat is not None:
            raise ValueError('Categorical representations require flat=True')
        return super().forward(x, pack_idx)
