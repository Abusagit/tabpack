"""Regression checks for the optional fused training variant."""

import copy

import pytest
import torch

from tabpackage import nn


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('dims', [[4, 32], [48, 64]])
def test_cosine_projection(monkeypatch, dims):
    from tabpackage import _fused_cosine

    torch.manual_seed(42)
    model = nn.TabPack(
        n_numerical_features=5,
        categorical_cardinalities=[3],
        d_out=1,
        n_blocks=[1, 2],
        d_block=[64, 128],
        dropout=0.0,
        pack_size=2,
        numerical_embeddings={
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': dims,
            'init_scale': [0.01, 0.1],
        },
        forward_impl='indexed',
    ).cuda()
    fused = copy.deepcopy(model)
    fused._fuse_cosine_linear = True
    calls = []
    original = _fused_cosine._project

    def track(inputs):
        calls.append(True)
        return original(inputs)

    monkeypatch.setattr(_fused_cosine, '_project', track)
    x = torch.randn(2, 17, 5, device='cuda', requires_grad=True)
    other = x.detach().clone().requires_grad_()
    cat = torch.randint(0, 3, (2, 17, 1), device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = model(x, cat)
        actual = fused(other, cat)
    assert calls == [True]
    grad = torch.randn_like(y)
    y.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(y, actual, rtol=0.03, atol=0.003)
    for a, b in zip(
        [x, *model.parameters()], [other, *fused.parameters()], strict=True
    ):
        assert (a.grad - b.grad).norm() <= 0.05 * a.grad.norm() + 1e-6
    model.eval()
    fused.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        torch.testing.assert_close(fused(other[0], cat[0]), model(x[0], cat[0]))
    assert calls == [True]


def test_cpu_falls_back_to_native():
    model = nn.TabPack(
        n_numerical_features=3,
        categorical_cardinalities=[],
        d_out=1,
        n_blocks=1,
        d_block=[64, 128],
        dropout=0.0,
        pack_size=2,
        numerical_embeddings={
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': [4, 8],
            'init_scale': [0.01, 0.1],
        },
        forward_impl='indexed',
        fuse_cosine_linear=True,
    )
    x = torch.randn(2, 11, 3)
    actual = model(x, None)
    model._fuse_cosine_linear = False
    torch.testing.assert_close(actual, model(x, None), rtol=0, atol=0)
