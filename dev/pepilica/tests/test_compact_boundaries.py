import pytest
import torch
from tabpack_experimental.tabpack_adapter import (
    ActiveTabPackBackend,
)
from torch import nn
from torch.nn import functional as F

from dev.pepilica.tests.helpers import _make_tabpack_pair, cuda
from tabpackage import nn as pack_nn
from tabpackage import optim


@cuda
@pytest.mark.parametrize(
    'embeddings,head', [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize('shared', [False, True])
def test_compact_boundaries(embeddings, head, shared):
    model, opt, backend, _, _ = _make_tabpack_pair(
        True,
        True,
        compact_embeddings=embeddings,
        grouped_head=head,
        rectangular_epilogue='relu_dropout',
        square_epilogue='relu_dropout',
        reclaim_threshold=0.25,
    )
    # Native scale starts at zero, which would hide all frequency gradients.
    with torch.no_grad():
        for p in model.num_module.parameters():
            p.uniform_(-0.5, 0.5)
    shape = (73,) if shared else (3, 73)
    x = torch.randn(*shape, 6, device='cuda')[..., ::2].requires_grad_()
    cat = torch.randint(3, (*shape, 1), device='cuda')
    params = [
        x,
        *model.num_module.parameters(),
        *(layer.block.weight for layer in backend.layers),
        *model.output.parameters(),
    ]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = model(x, cat)
        ref = backend.original_model_forward(x, cat)
    torch.testing.assert_close(y, ref, rtol=0.01, atol=0.002)
    dy = torch.randn_like(y)
    actual = torch.autograd.grad(y, params, dy)
    expected = torch.autograd.grad(ref, params, dy)
    assert all(g.abs().sum() > 0 for g in actual[:5])
    for grad, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, target, rtol=0.01, atol=0.002)
    assert backend.embedding_calls == int(embeddings)
    assert backend.head_calls == int(head)
    remove = torch.tensor([1], device='cuda')
    mapping = model.remove(pack_idx=remove)
    optim.optimizer_pack_remove(opt, pack_idx=remove, old_to_new_parameters=mapping)
    backend.ids[:] = [0, 2]
    backend.reclaim_inactive()
    model.eval()
    if not shared:
        x, cat = x[0], cat[0]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for idx in (None, [-1, 0], [1], [1, 1]):
            indices = None if idx is None else torch.tensor(idx, device='cuda')
            torch.testing.assert_close(
                model(x, cat, indices),
                backend.original_model_forward(x, cat, indices),
                rtol=0.01,
                atol=0.002,
            )
    assert backend.embedding_calls == 4 * int(embeddings)
    assert backend.head_calls == 4 * int(head)
    backend.remove()
    assert model.forward == backend.original_model_forward


@cuda
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('outputs', [1, 3])
def test_grouped_head_gradients(dtype, outputs):
    from tabpack_experimental.grouped_head import GroupedHead
    from tabpack_experimental.transfers import ActivationTransfer

    widths = (7, 131, 32)
    n, batch = len(widths), 67
    plan = ActivationTransfer(
        [(batch, h) for h in widths], (n, batch, max(widths)), 'cuda'
    )
    x = torch.randn(batch, sum(widths), device='cuda', dtype=dtype, requires_grad=True)
    w = torch.randn(n, outputs, max(widths), device='cuda', requires_grad=True)
    b = torch.randn(n, outputs, device='cuda', requires_grad=True)
    y = GroupedHead.apply(x, w, b, plan)
    ref = torch.stack(
        [
            F.linear(
                part.float(), w[i, :, :h].to(dtype).float(), b[i].to(dtype).float()
            )
            for i, (part, h) in enumerate(zip(x.split(widths, 1), widths, strict=True))
        ]
    ).to(dtype)
    torch.testing.assert_close(y, ref, rtol=0.01, atol=0.002)
    dy = torch.randn(outputs, batch, n, device='cuda', dtype=dtype).transpose(0, 2)
    grads = torch.autograd.grad(y, (x, w, b), dy)
    expected = torch.autograd.grad(ref, (x, w, b), dy)
    for a, r in zip(grads, expected, strict=True):
        torch.testing.assert_close(a, r, rtol=0.01, atol=0.002)


@cuda
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('dims', [(1, 1, 1), (1, 4, 7)])
def test_compact_cosine_gradients(dtype, dims):
    from tabpack_experimental.compact_embeddings import CompactCosine
    from tabpack_experimental.fixed_slot_matrix import FeatureColumnTransfer

    n, features, batch = len(dims), 3, 129
    module = pack_nn.CosineEmbeddingsPack(
        features, list(dims), init_scale=0.1, pack_size=n
    ).cuda()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.3, 0.3)
    x = torch.randn(n, batch, features, device='cuda', requires_grad=True)
    columns = [
        [f * max(dims) + j for f in range(features) for j in range(d)] for d in dims
    ]
    plan = FeatureColumnTransfer(columns, range(n), device='cuda')
    args = (
        x,
        module.weight,
        module.bias,
        module.elementwise_affine_weight,
        module.elementwise_affine_bias,
    )
    actual = CompactCosine.apply(x, None, *args[1:], plan, dtype)
    expected = plan.pack(module(x).flatten(-2), dtype)
    torch.testing.assert_close(actual, expected, atol=0.0001, rtol=0.01)
    dy = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, args, dy)
    ref = torch.autograd.grad(expected, args, dy)
    for a, b in zip(grads, ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_compact_options_require_compatible_inputs():
    model = nn.Module()
    model.num_module = None
    with pytest.raises(ValueError, match='CosineEmbeddingsPack'):
        ActiveTabPackBackend(model, None, [], [], compact_embeddings=True)
    with pytest.raises(ValueError, match='grouped first'):
        ActiveTabPackBackend(None, None, [], [], grouped_first=False, grouped_head=True)
