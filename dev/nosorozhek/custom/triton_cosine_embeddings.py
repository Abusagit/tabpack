"""Opt-in compact cosine representations and safe linear prefix metadata."""

from __future__ import annotations

import torch
from torch import Tensor

from tabpackage import nn

from .kernels.cosine_embeddings import compact_cosine

_StockTabPack = nn.TabPack
_StockCosineEmbeddingsPack = nn.CosineEmbeddingsPack


class TritonCosineEmbeddingsPack(_StockCosineEmbeddingsPack):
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
            for t in (self.weight, self.bias, self.elementwise_affine_weight,
                      self.elementwise_affine_bias, self.d_embedding)
        )
        if x.shape[0] != weight.shape[0]:
            raise ValueError('The input pack size must match the selected parameters')
        if sizes is None:
            sizes = torch.full((x.shape[0],), self.max_d_embedding,
                               dtype=torch.int32, device=x.device)
        if cat is None:
            cat = x.new_empty((*x.shape[:2], 0))
        if cat.ndim != 3 or cat.shape[:2] != x.shape[:2]:
            raise ValueError(
                'Categorical input must match the numerical pack and batch'
            )
        return compact_cosine(
            x, weight.contiguous(), bias.contiguous(), scale.contiguous(),
            shift.contiguous(), sizes, cat,
        )

    def forward(self, x: Tensor, pack_idx: Tensor | None = None, *,
                cat: Tensor | None = None, flat: bool = False) -> Tensor:
        result = self.forward_compact(x, cat, pack_idx)
        if flat:
            return result
        if cat is not None:
            raise ValueError('Categorical representations require flat=True')
        return result.reshape(
            *x.shape[:2], x.shape[-1], self.max_d_embedding
        )


class PrefixTabPack(_StockTabPack):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.backbone.blocks[0].linear.enable_dense_input_optimization = False
        for previous, block in zip(self.backbone.blocks, self.backbone.blocks[1:]):
            block.linear.enable_dense_input_optimization = (
                type(previous.activation) is torch.nn.ReLU
            )
        self.output.enable_dense_input_optimization = all(
            type(block.activation) is torch.nn.ReLU for block in self.backbone.blocks
        )


class CompactTabPack(PrefixTabPack):
    def __init__(self, **kwargs) -> None:
        embeddings = kwargs.get('numerical_embeddings')
        if embeddings is not None:
            if embeddings.get('type') not in (
                _StockCosineEmbeddingsPack, TritonCosineEmbeddingsPack
            ):
                raise ValueError('Compact embeddings require CosineEmbeddingsPack')
            kwargs['numerical_embeddings'] = {
                **embeddings, 'type': TritonCosineEmbeddingsPack
            }
        super().__init__(**kwargs)
        self.backbone.blocks[0].linear.enable_dense_input_optimization = isinstance(
            self.num_module, TritonCosineEmbeddingsPack
        )

    def forward(self, x_num, x_cat, pack_idx=None):
        if not isinstance(self.num_module, TritonCosineEmbeddingsPack):
            return super().forward(x_num, x_cat, pack_idx)
        if x_num is None:
            raise ValueError('Numerical features are required for cosine embeddings')
        if x_cat is None:
            if self.cat_module is not None:
                raise ValueError('Categorical features are required')
            cat = None
        else:
            if self.cat_module is None:
                raise ValueError('Categorical features were not configured')
            cat = self.pack_view(
                self.cat_module(x_cat).to(torch.get_default_dtype()), pack_idx
            )
        x = self.num_module(
            self.pack_view(x_num, pack_idx), pack_idx, cat=cat, flat=True
        )
        return self.output(self.backbone(x, pack_idx), pack_idx)


def install_model_replacements(compact_embeddings: bool = False) -> None:
    nn.TabPack = CompactTabPack if compact_embeddings else PrefixTabPack
