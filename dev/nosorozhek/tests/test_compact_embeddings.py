"""Compact representation parity and prefix-layout regressions."""

import contextlib

import pytest
import torch

from dev.nosorozhek.custom.triton_cosine_embeddings import (
    CompactTabPack,
    PrefixTabPack,
    TritonCosineEmbeddingsPack,
    install_model_replacements,
)
from dev.nosorozhek.custom.triton_linear_coo import TritonCOOLinearPack
from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from dev.nosorozhek.custom.triton_muon import TritonMuonAdamWPack
from tabpackage import nn, optim


def reference_compact(module, x, cat=None, pack_idx=None):
    y = nn.CosineEmbeddingsPack.forward(module, x, pack_idx)
    sizes = nn._get_tensor_pack(module.d_embedding, pack_idx)
    if sizes is None:
        sizes = [module.max_d_embedding] * x.shape[0]
    rows = []
    capacity = x.shape[-1] * module.max_d_embedding + (
        0 if cat is None else cat.shape[-1]
    )
    for i, d in enumerate(sizes):
        z = y[i, ..., :d].flatten(-2)
        if cat is not None:
            z = torch.cat([z, cat[i]], -1)
        rows.append(torch.nn.functional.pad(z, (0, capacity - z.shape[-1])))
    return torch.stack(rows)


def randomize(module):
    with torch.no_grad():
        module.weight.normal_(std=0.2)
        module.bias.normal_(std=0.1)
        module.elementwise_affine_weight.normal_()
        module.elementwise_affine_bias.normal_(std=0.1)


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    return 'cuda'


@pytest.mark.parametrize('embedding_sizes', [[1, 3, 5], 4, 1])
@pytest.mark.parametrize('cats', [0, 5])
@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('input_dtype', [torch.float32, torch.bfloat16, torch.float16])
def test_embedding_forward_backward(device, embedding_sizes, cats, shared, input_dtype):
    torch.manual_seed(42)
    kwargs = {
        'n_features': 3,
        'd_embedding': embedding_sizes,
        'max_d_embedding': 7 if isinstance(embedding_sizes, list) else embedding_sizes,
        'init_scale': 1.0,
        'pack_size': 3,
    }
    ref = nn.CosineEmbeddingsPack(**kwargs).to(device)
    randomize(ref)
    custom = TritonCosineEmbeddingsPack(**kwargs).to(device)
    custom.load_state_dict(ref.state_dict())
    # Both the input and upstream gradients have nontrivial strides.
    source = torch.randn(1 if shared else 3, 3, 17, device=device, dtype=input_dtype).mT
    sources = [source.detach().clone().requires_grad_() for _ in range(2)]
    inputs = [x.expand(3, -1, -1) if shared else x for x in sources]
    cat = torch.randn(3, 17, cats, device=device)
    expected = reference_compact(ref, inputs[0], cat)
    actual = custom.forward_compact(inputs[1], cat)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    gradient = torch.randn(3, 17, actual.shape[-1] * 2, device=device)[..., ::2]
    expected.backward(gradient)
    actual.backward(gradient)
    pairs = [(sources[1].grad, sources[0].grad)] + [
        (p.grad, q.grad) for p, q in zip(custom.parameters(), ref.parameters())
    ]
    for value, reference in pairs:
        tolerance = 0.01 if value.dtype != torch.float32 else 3e-4
        torch.testing.assert_close(value, reference, rtol=tolerance, atol=tolerance)
    sizes = (
        embedding_sizes if isinstance(embedding_sizes, list) else [embedding_sizes] * 3
    )
    for i, size in enumerate(sizes):
        assert not actual[i, :, 3 * size + cats :].count_nonzero()


def test_embedding_multitile_gradients(device):
    torch.manual_seed(42)
    kwargs = {
        'n_features': 3,
        'd_embedding': [1, 33, 64],
        'max_d_embedding': 64,
        'init_scale': 1.0,
        'pack_size': 3,
    }
    reference_module = nn.CosineEmbeddingsPack(**kwargs).to(device)
    randomize(reference_module)
    custom_module = TritonCosineEmbeddingsPack(**kwargs).to(device)
    custom_module.load_state_dict(reference_module.state_dict())
    numerical_source = torch.randn(3, 3, 65, device=device).mT
    categorical_source = torch.randn(3, 65, 10, device=device)[..., ::2]
    numerical_inputs = [numerical_source.detach().requires_grad_() for _ in range(2)]
    categorical_inputs = [
        categorical_source.detach().requires_grad_() for _ in range(2)
    ]
    expected = reference_compact(
        reference_module,
        numerical_inputs[0],
        categorical_inputs[0],
    )
    actual = custom_module.forward_compact(numerical_inputs[1], categorical_inputs[1])
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    upstream_gradient = torch.randn(6, actual.shape[-1] * 2, 130, device=device)[
        ::2, ::2, ::2
    ].transpose(1, 2)
    expected.backward(upstream_gradient)
    actual.backward(upstream_gradient)
    reference_tensors = [
        numerical_inputs[0],
        categorical_inputs[0],
        *reference_module.parameters(),
    ]
    custom_tensors = [
        numerical_inputs[1],
        categorical_inputs[1],
        *custom_module.parameters(),
    ]
    for actual_tensor, reference_tensor in zip(custom_tensors, reference_tensors):
        torch.testing.assert_close(
            actual_tensor.grad,
            reference_tensor.grad,
            rtol=3e-4,
            atol=3e-4,
        )


def test_embedding_forward_grid_boundary(device):
    module = TritonCosineEmbeddingsPack(
        256, 64, init_scale=1.0, pack_size=1
    ).to(device)
    randomize(module)
    x = torch.randn(1, 1024, 256, device=device)
    with torch.no_grad():
        actual = module.forward_compact(x)
        expected = reference_compact(module, x)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize('mutation', ['replace', 'remove', 'select', 'state_dict'])
def test_embedding_layout_changes(device, mutation):
    custom = TritonCosineEmbeddingsPack(
        2, [1, 3, 5], max_d_embedding=7, init_scale=1.0, pack_size=3
    ).to(device)
    randomize(custom)
    source = torch.randn(3, 7, 2, device=device)
    custom(source, flat=True).sum().backward()
    idx = torch.tensor([0], device=device)
    if mutation == 'replace':
        custom.replace(pack_idx=idx, d_embedding=[6])
    elif mutation == 'remove':
        custom.remove(pack_idx=idx)
    elif mutation == 'state_dict':
        state = custom.state_dict()
        state['d_embedding'] = state['d_embedding'].flip(0)
        custom.load_state_dict(state)
    if mutation == 'select':
        custom.eval()
    context = (
        custom.temporarily_select(pack_idx=torch.tensor([2, 0], device=device))
        if mutation == 'select'
        else contextlib.nullcontext()
    )
    with context:
        x = torch.randn(custom.pack_size, 7, 2, device=device)
        actual = custom(x, flat=True)
        torch.testing.assert_close(
            actual, reference_compact(custom, x), rtol=2e-4, atol=2e-5
        )
        actual.sum().backward()


def test_embedding_indexed(device):
    module = TritonCosineEmbeddingsPack(2, [1, 3, 5], init_scale=1.0, pack_size=3).to(
        device
    )
    randomize(module)
    idx = torch.tensor([-1, 0, -1], device=device)
    x = torch.randn(3, 11, 2, device=device, requires_grad=True)
    expected = reference_compact(module, x, pack_idx=idx)
    actual = module(x, idx, flat=True)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    gp = torch.randn_like(actual)
    params = [x, *module.parameters()]
    reference_grads = torch.autograd.grad(expected, params, gp, retain_graph=True)
    actual_grads = torch.autograd.grad(actual, params, gp)
    for value, reference in zip(actual_grads, reference_grads):
        torch.testing.assert_close(value, reference, rtol=3e-4, atol=3e-4)


def test_embedding_preserves_feature_axis():
    module = TritonCosineEmbeddingsPack(
        2, [2, 4], init_scale=1.0, pack_size=2
    )
    randomize(module)
    x = torch.randn(2, 7, 2)
    actual = module(x)
    expected = nn.CosineEmbeddingsPack.forward(module, x)
    torch.testing.assert_close(actual[0, :, 1, :2], expected[0, :, 1, :2])
    torch.testing.assert_close(actual, expected)


def test_embedding_backward_without_input_gradient(device):
    module = TritonCosineEmbeddingsPack(
        2, [2, 5], init_scale=1.0, pack_size=2
    ).to(device)
    randomize(module)
    x = torch.randn(2, 41, 2, device=device)
    expected = reference_compact(module, x)
    actual = module(x, flat=True)
    upstream = torch.randn_like(actual)
    parameters = tuple(module.parameters())
    for result, reference in zip(
        torch.autograd.grad(actual, parameters, upstream),
        torch.autograd.grad(expected, parameters, upstream),
        strict=True,
    ):
        torch.testing.assert_close(result, reference, rtol=3e-4, atol=3e-4)


def make_models(
    device, monkeypatch, linear_type=TritonGroupedLinearPack, activation=torch.nn.ReLU
):
    kwargs = {
        'n_numerical_features': 2,
        'categorical_cardinalities': [3, 2],
        'd_out': 2,
        'n_blocks': [1, 2],
        'd_block': [8, 12],
        'dropout': 0.0,
        'pack_size': 2,
        'numerical_embeddings': {
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': [2, 4],
            'init_scale': 1.0,
        },
        'activation': {'type': activation},
        'forward_impl': 'indexed',
    }
    original = PrefixTabPack(**kwargs).to(device)
    randomize(original.num_module)
    with monkeypatch.context() as patch:
        patch.setattr(nn, 'LinearPack', linear_type)
        custom = CompactTabPack(**kwargs).to(device)
    custom.load_state_dict(original.state_dict(), embedding_layout='stock')
    permutations = []
    for size in [2, 4]:
        active = [f * 4 + e for f in range(2) for e in range(size)] + list(range(8, 13))
        permutation = active + [i for i in range(13) if i not in active]
        permutations.append(permutation)
    return original, custom, permutations


def test_checkpoint_load_requires_known_layout(monkeypatch):
    original, custom, perms = make_models('cpu', monkeypatch)
    stock = original.state_dict()
    weight_key = 'backbone.blocks.0.linear.weight'
    expected = torch.stack(
        [stock[weight_key][i][:, perm] for i, perm in enumerate(perms)]
    )
    with pytest.raises(RuntimeError, match='embedding_layout'):
        custom.load_state_dict(stock, strict=False)
    torch.testing.assert_close(custom.state_dict()[weight_key], expected)

    saved = {name: value.clone() for name, value in custom.state_dict().items()}
    with torch.no_grad():
        custom.backbone.blocks[0].linear.weight.zero_()
    custom.load_state_dict(saved)
    torch.testing.assert_close(custom.state_dict()[weight_key], expected)
    with pytest.raises(ValueError, match='already uses the compact'):
        custom.load_state_dict(saved, embedding_layout='stock')

    del saved['_compact_embedding_layout']
    with torch.no_grad():
        custom.backbone.blocks[0].linear.weight.zero_()
    custom.load_state_dict(saved, embedding_layout='compact')
    torch.testing.assert_close(custom.state_dict()[weight_key], expected)


def test_checkpoint_uses_registered_module_paths(monkeypatch):
    original, custom, perms = make_models('cpu', monkeypatch)
    for model in (original, custom):
        for parent, old_name, new_name in (
            (model, 'num_module', 'embeddings'),
            (model.backbone.blocks[0], 'linear', 'projection'),
        ):
            child = getattr(parent, old_name)
            delattr(parent, old_name)
            parent.add_module(new_name, child)
            object.__setattr__(parent, old_name, child)

    stock = original.state_dict()
    container = torch.nn.ModuleDict({'model': custom})
    with pytest.raises(RuntimeError, match='embedding_layout'):
        container.load_state_dict(
            {f'model.{key}': value for key, value in stock.items()}, strict=False
        )

    custom.num_module.d_embedding[0] = 3
    custom.load_state_dict(stock, embedding_layout='stock')
    weight_key = 'backbone.blocks.0.projection.weight'
    expected = torch.stack(
        [stock[weight_key][i][:, perm] for i, perm in enumerate(perms)]
    )
    torch.testing.assert_close(custom.state_dict()[weight_key], expected)


@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, TritonCOOLinearPack])
@pytest.mark.parametrize('amp_dtype', [None, torch.bfloat16, torch.float16])
def test_model_parity(monkeypatch, linear_type, amp_dtype):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    torch.manual_seed(42)
    original, custom, perms = make_models('cuda', monkeypatch, linear_type)
    source = torch.randn(17, 2, device='cuda')
    x, y = [source.clone().requires_grad_() for _ in range(2)]
    cats = torch.stack(
        [
            torch.randint(0, 4, (17,), device='cuda'),
            torch.randint(0, 3, (17,), device='cuda'),
        ],
        -1,
    )
    context = (
        contextlib.nullcontext()
        if amp_dtype is None
        else torch.autocast('cuda', dtype=amp_dtype)
    )
    with context:
        expected, actual = original(x, cats), custom(y, cats)
    torch.testing.assert_close(
        actual, expected, rtol=0.015, atol=0.02 if amp_dtype else 2e-5
    )
    gradient = torch.randn_like(actual)
    expected.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(
        y.grad, x.grad, rtol=0.03, atol=0.03 if amp_dtype else 3e-5
    )
    for (name, value), (_, reference) in zip(
        custom.named_parameters(), original.named_parameters()
    ):
        target = reference.grad
        if name == 'backbone.blocks.0.linear.weight':
            target = torch.stack([target[i][:, perm] for i, perm in enumerate(perms)])
        torch.testing.assert_close(
            value.grad, target, rtol=0.03, atol=0.03 if amp_dtype else 3e-4
        )
    assert custom.backbone.blocks[0].linear.enable_dense_input_optimization
    assert custom.backbone.blocks[1].linear.enable_dense_input_optimization
    assert custom.output.enable_dense_input_optimization
    assert not original.backbone.blocks[0].linear.enable_dense_input_optimization


def test_prefix_metadata_and_install(monkeypatch):
    monkeypatch.setattr(nn, 'TabPack', nn.TabPack)
    for enabled, expected in [
        (True, CompactTabPack),
        (False, PrefixTabPack),
        (True, CompactTabPack),
    ]:
        install_model_replacements(enabled)
        assert nn.TabPack is expected
    for activation in [torch.nn.ReLU, torch.nn.Sigmoid]:
        _, custom, _ = make_models('cpu', monkeypatch, activation=activation)
        assert custom.backbone.blocks[1].linear.enable_dense_input_optimization == (
            activation is torch.nn.ReLU
        )
        assert custom.output.enable_dense_input_optimization == (
            activation is torch.nn.ReLU
        )


def test_prefix_cache_switch():
    layer = TritonGroupedLinearPack(
        in_features=[3, 8], out_features=[2, 9], pack_size=2
    )
    assert layer._get_prefix_sums(7)[0].tolist() == [8, 8]
    layer.enable_dense_input_optimization = True
    assert layer._get_prefix_sums(7)[0].tolist() == [3, 8]
    layer.enable_dense_input_optimization = False
    assert layer._get_prefix_sums(7)[0].tolist() == [8, 8]


@pytest.mark.parametrize('algorithm', ['standard', 'gram'])
def test_compact_muon(monkeypatch, algorithm):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from dev.nosorozhek.custom.torch_gram_muon import TorchGramMuonAdamWPack

    original, custom, permutations = make_models('cuda', monkeypatch)
    a, b = original.backbone.blocks[0].linear, custom.backbone.blocks[0].linear
    ref_cls = optim.MuonAdamWPack
    if algorithm == 'gram':
        from dev.nosorozhek.custom.gram_utils import estimate_newton_schulz_flops
        from dev.nosorozhek.custom.kernels.gram_newton_schulz import GramNewtonSchulz

        plan = GramNewtonSchulz(b, b.weight.device, (64, 64, 64, 4, 2))
        regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, 5)
        if gram < regular:
            ref_cls = TorchGramMuonAdamWPack
    opts = []
    for cls, layer in [(ref_cls, a), (TritonMuonAdamWPack, b)]:
        opts.append(
            cls(
                [cls.make_muon_parameter_group(layer)],
                pack_size=2,
                adamw_lr=0.001,
                muon_lr=0.01,
                weight_decay=0.01,
                allow_inplace_grad_mutation=False,
                **(
                    {'newton_schulz_algorithm': algorithm}
                    if cls is TritonMuonAdamWPack
                    else {}
                ),
            )
        )
    for _ in range(3):
        g = torch.randn_like(a.weight)
        for i, size in enumerate([2, 4]):
            valid = [f * 4 + e for f in range(2) for e in range(size)] + list(
                range(8, 13)
            )
            invalid = [j for j in range(13) if j not in valid]
            g[i, :, invalid] = 0
            g[i, a.out_features[i] :] = 0
        a.weight.grad = g.clone()
        b.weight.grad = torch.stack(
            [g[i][:, perm] for i, perm in enumerate(permutations)]
        )
        for opt in opts:
            opt.step()
        target = torch.stack(
            [a.weight[i][:, perm] for i, perm in enumerate(permutations)]
        )
        torch.testing.assert_close(b.weight, target, rtol=0.03, atol=3e-4)
    plan = opts[1]._plans[b][1]
    axis = 0 if plan.transpose else 1
    assert plan.layouts[2][0].view(3, 2)[axis].tolist() == [9, 13]
    b.enable_dense_input_optimization = False
    opts[1].step()
    assert opts[1]._plans[b][1] is not plan


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float64])
def test_rejects_reduced_parameters(device, dtype):
    custom = TritonCosineEmbeddingsPack(2, [1, 3], init_scale=1.0, pack_size=2).to(
        device=device, dtype=dtype
    )
    x = torch.randn(2, 7, 2, device=device)
    with pytest.raises(TypeError, match='parameters must be FP32'):
        custom(x, flat=True)


@pytest.mark.parametrize('operand', ['x', 'cat'])
@pytest.mark.parametrize('dtype', [torch.float64, torch.int64])
def test_rejects_unsupported_inputs(device, operand, dtype):
    custom = TritonCosineEmbeddingsPack(2, [1, 3], init_scale=1.0, pack_size=2).to(
        device
    )
    x = torch.randn(2, 7, 2, device=device)
    cat = torch.randn(2, 7, 3, device=device)
    if operand == 'x':
        x = x.to(dtype)
    else:
        cat = cat.to(dtype)
    with pytest.raises(TypeError, match=f'cosine {operand} supports only'):
        custom.forward_compact(x, cat)


def test_rejects_cpu_inputs():
    custom = TritonCosineEmbeddingsPack(2, [1, 3], init_scale=1.0, pack_size=2)
    with pytest.raises(ValueError, match='same CUDA device'):
        custom(torch.randn(2, 7, 2), flat=True)


@pytest.mark.parametrize('batch,features', [(0, 2), (7, 0), (0, 0)])
def test_empty_embeddings(device, batch, features):
    custom = TritonCosineEmbeddingsPack(
        features, [1, 3], init_scale=1.0, pack_size=2
    ).to(device)
    x = torch.randn(2, batch, features, device=device, requires_grad=True)
    cat = torch.randn(2, batch, 3, device=device, requires_grad=True)
    actual = custom.forward_compact(x, cat)
    expected = reference_compact(custom, x, cat)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert not x.grad.count_nonzero()
    assert all(
        p.grad is not None and not p.grad.count_nonzero() for p in custom.parameters()
    )
    torch.testing.assert_close(cat.grad, torch.ones_like(cat))


def test_compiled_model(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    _, model, _ = make_models('cuda', monkeypatch)
    model.backbone._forward_impl = nn.MLPBackbonePack.ForwardImpl.DENSE
    x = torch.randn(7, 2, device='cuda')
    cat = torch.zeros(7, 2, device='cuda', dtype=torch.long)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        expected = model(x, cat)
    expected.sum().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    compiled = torch.compile(model)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        actual = compiled(x, cat)
    actual.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.03)
    for p, reference in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, reference, rtol=0.03, atol=0.03)


@pytest.mark.parametrize('mutation', ['replace', 'remove', 'state_dict', 'select'])
def test_model_layout_changes(monkeypatch, mutation):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    _, model, _ = make_models('cuda', monkeypatch)
    layer = model.backbone.blocks[0].linear
    optimizer = TritonMuonAdamWPack(
        [TritonMuonAdamWPack.make_muon_parameter_group(layer)],
        pack_size=2,
        adamw_lr=0.001,
        muon_lr=0.01,
        weight_decay=0.0,
        support_replacement=True,
        allow_inplace_grad_mutation=False,
    )
    idx = torch.tensor([0], device='cuda')

    def check():
        x = torch.randn(model.pack_size, 9, 2, device='cuda', requires_grad=True)
        cat = torch.zeros(model.pack_size, 9, 2, device='cuda', dtype=torch.long)
        actual = model(x, cat)
        encoded = model.cat_module(cat).float()
        packed = reference_compact(model.num_module, x, encoded)
        expected = model.output(model.backbone(packed))
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        model.zero_grad(set_to_none=True)
        actual.sum().backward()
        optimizer.step()
        assert layer._get_prefix_sums(9)[0].tolist() == layer.in_features.tolist()
        plan = optimizer._plans[layer][1]
        axis = 0 if plan.transpose else 1
        assert (
            plan.layouts[2][0].view(3, model.pack_size)[axis].tolist()
            == layer.in_features.tolist()
        )

    check()
    if mutation == 'replace':
        model.replace(
            pack_idx=idx, numerical_embeddings={'d_embedding': [3]}, d_block=[10]
        )
        optimizer.replace(pack_idx=idx, module=model)
        check()
    elif mutation == 'remove':
        old_to_new = model.remove(pack_idx=idx)
        optim.optimizer_pack_remove(
            optimizer, pack_idx=idx, old_to_new_parameters=old_to_new
        )
        check()
    elif mutation == 'state_dict':
        state = model.state_dict()
        state['num_module.d_embedding'] = torch.tensor([3, 4], device='cuda')
        state['backbone.blocks.0.linear.in_features'] = torch.tensor(
            [11, 13], device='cuda'
        )
        model.load_state_dict(state)
        # This represents loading a new model; its optimizer state is reset too.
        optimizer.state.clear()
        check()
    else:
        model.eval()
        with model.temporarily_select(pack_idx=torch.tensor([1, 0], device='cuda')):
            x = torch.randn(9, 2, device='cuda')
            cat = torch.zeros(9, 2, device='cuda', dtype=torch.long)
            torch.testing.assert_close(
                model(x, cat),
                model.output(
                    model.backbone(
                        reference_compact(
                            model.num_module,
                            model.pack_view(x),
                            model.pack_view(model.cat_module(cat).float()),
                        )
                    )
                ),
                rtol=2e-4,
                atol=2e-5,
            )
        model.train()
        check()


def test_embedding_module_hook(device, monkeypatch):
    _, model, _ = make_models(device, monkeypatch, linear_type=nn.LinearPack)
    calls = []
    handle = model.num_module.register_forward_hook(lambda *args: calls.append(True))
    model(
        torch.randn(7, 2, device=device),
        torch.zeros(7, 2, dtype=torch.long, device=device),
    )
    handle.remove()
    assert calls == [True]
