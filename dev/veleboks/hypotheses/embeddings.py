"""Independent H2/H6 experiments; production defaults are unchanged.

H2 uses the existing numerical-embedding compilation flag. H6 evaluates cosine
embeddings in BF16 while keeping all parameters and accumulated gradients FP32.
It deliberately does not change the surrounding TabPack categorical concat: that
concat currently promotes the result back to FP32 before the autocast GEMM.
"""

import os

import torch

from tabpackage import nn


def bf16_cosine_forward(self, x, pack_idx=None):
    if x.ndim != 3:
        raise ValueError('The input must have three dimensions')
    if x.shape[-1] != self.weight.shape[-2]:
        raise ValueError(
            'The number of input features must match the number of features'
            ' configured for the embeddings'
        )
    if pack_idx is not None:
        nn.check_pack_idx(pack_idx, self.pack_size)

    weight = nn._get_tensor_pack(self.weight, pack_idx)
    bias = nn._get_tensor_pack(self.bias, pack_idx)
    affine_weight = nn._get_tensor_pack(self.elementwise_affine_weight, pack_idx)
    affine_bias = nn._get_tensor_pack(self.elementwise_affine_bias, pack_idx)
    d_embedding = nn._get_tensor_pack(self.d_embedding, pack_idx)
    # Keep FP32 parameter scaling before the casts. No master parameter is changed.
    weight = (weight * (2 * torch.pi)).to(torch.bfloat16)
    bias = (bias * (2 * torch.pi)).to(torch.bfloat16)
    affine_weight = affine_weight.to(torch.bfloat16)
    affine_bias = affine_bias.to(torch.bfloat16)
    if d_embedding is not None:
        mask = (
            torch.arange(self.max_d_embedding, device=x.device)[None]
            < d_embedding[:, None]
        ).to(torch.bfloat16).unsqueeze(-2)
        affine_weight = affine_weight * mask
        affine_bias = affine_bias * mask

    x_input = x.to(torch.bfloat16)
    angles = torch.addcmul(
        bias.unsqueeze(nn.BATCH_DIM),
        weight.unsqueeze(nn.BATCH_DIM),
        x_input[..., None],
    )
    result = torch.cos(angles)
    if self._concat_input:
        result = torch.cat([x_input[..., None], result], dim=-1)
    return torch.addcmul(
        affine_bias.unsqueeze(nn.BATCH_DIM),
        affine_weight.unsqueeze(nn.BATCH_DIM),
        result,
    )


def install(hypothesis=None):
    """Install exactly one hypothesis before common.run builds its model."""
    hypothesis = hypothesis or os.environ.get('TABPACK_HYPOTHESIS')
    if hypothesis == 'h2':
        from common import run

        original = run.build_train_kwargs

        def build_train_kwargs(*args, **kwargs):
            result = original(*args, **kwargs)
            result['compile_model_numerical_embeddings'] = True
            return result

        run.build_train_kwargs = build_train_kwargs
    elif hypothesis == 'h6':
        nn.CosineEmbeddingsPack.forward = bf16_cosine_forward
    else:
        raise ValueError(f'Unsupported embedding hypothesis: {hypothesis!r}')
