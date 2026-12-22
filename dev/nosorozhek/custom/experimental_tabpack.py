"""Assemble experimental TabPack modules using the stock constructor."""

import copy

import torch

from tabpackage import nn

from .compact_parameters import CompactParameterModule
from .triton_cosine_embeddings import TritonCosineEmbeddingsPack

_LAYOUT_KEY = '_compact_embedding_layout'


class ExperimentalTabPack(nn.TabPack):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        prefix_embeddings = isinstance(self.num_module, TritonCosineEmbeddingsPack)
        self.backbone.blocks[
            0
        ].linear.enable_dense_input_optimization = prefix_embeddings
        for previous, block in zip(self.backbone.blocks, self.backbone.blocks[1:]):
            block.linear.enable_dense_input_optimization = (
                type(previous.activation) is torch.nn.ReLU
            )
        self.output.enable_dense_input_optimization = all(
            type(block.activation) is torch.nn.ReLU for block in self.backbone.blocks
        )
        if prefix_embeddings:
            self._compact_embedding_layout = nn.BufferPack(
                torch.ones(self.pack_size, dtype=torch.bool)
            )
        for module in self.modules():
            if isinstance(module, CompactParameterModule):
                module.compact_parameters()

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
                    numeric_width = embeddings.get_output_shape()[0] * max_size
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
