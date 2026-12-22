"""Opt-in compact cosine representations and safe linear prefix metadata."""

from __future__ import annotations

import copy

import torch
from torch import Tensor

from tabpackage import nn

from .kernels.cosine_embeddings import compact_cosine

_StockTabPack = nn.TabPack
_StockCosineEmbeddingsPack = nn.CosineEmbeddingsPack
_LAYOUT_KEY = '_compact_embedding_layout'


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
        if flat:
            return self.forward_compact(x, cat, pack_idx)
        if cat is not None:
            raise ValueError('Categorical representations require flat=True')
        return super().forward(x, pack_idx)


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
        if isinstance(self.num_module, TritonCosineEmbeddingsPack):
            self._compact_embedding_layout = nn.BufferPack(
                torch.ones(self.pack_size, dtype=torch.bool)
            )

    def _state_key(self, module: torch.nn.Module, field: str) -> str:
        return next(
            f'{path}.{field}' for path, child in self.named_modules() if child is module
        )

    def load_state_dict(
        self, state_dict, strict=True, assign=False, *, embedding_layout=None
    ):
        embeddings = self.num_module
        if embedding_layout is not None and isinstance(
            embeddings, TritonCosineEmbeddingsPack
        ):
            if embedding_layout not in ('stock', 'compact'):
                raise ValueError("embedding_layout must be 'stock' or 'compact'")
            if _LAYOUT_KEY in state_dict and embedding_layout == 'stock':
                raise ValueError('Checkpoint already uses the compact embedding layout')
            weight_key = self._state_key(self.backbone.blocks[0].linear, 'weight')
            if _LAYOUT_KEY not in state_dict and weight_key in state_dict:
                state_dict = copy.copy(state_dict)
                weight = state_dict[weight_key]
                sizes_key = self._state_key(embeddings, 'd_embedding')
                sizes = state_dict.get(sizes_key, embeddings.d_embedding)
                if embedding_layout == 'stock' and sizes is not None:
                    columns = torch.arange(weight.shape[-1], device=weight.device)
                    max_size = embeddings.max_d_embedding
                    numeric_width = embeddings.weight.shape[-2] * max_size
                    padding = (columns < numeric_width) & (
                        columns % max_size >= sizes.to(weight.device)[:, None]
                    )
                    order = (columns + weight.shape[-1] * padding).argsort(dim=-1)
                    state_dict[weight_key] = weight.gather(
                        2, order[:, None, :].expand_as(weight)
                    )
                state_dict[_LAYOUT_KEY] = weight.new_ones(
                    (weight.shape[0],), dtype=torch.bool
                )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if (
            isinstance(self.num_module, TritonCosineEmbeddingsPack)
            and prefix + _LAYOUT_KEY not in state_dict
            and prefix + self._state_key(self.backbone.blocks[0].linear, 'weight')
            in state_dict
        ):
            raise RuntimeError(
                'Checkpoint has no embedding layout marker. '
                "Set embedding_layout='stock' or 'compact' to match the checkpoint."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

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
