"""Compare original and Triton packs using identical random data."""

import contextlib

import pytest
import torch

from dev.nosorozhek.custom.gram_utils import estimate_newton_schulz_flops
from dev.nosorozhek.custom.kernels.gram_newton_schulz import GramNewtonSchulz
from dev.nosorozhek.custom.kernels.linear_coo import _tile_coordinates
from dev.nosorozhek.custom.kernels.newton_schulz import NewtonSchulz
from dev.nosorozhek.custom.torch_gram_muon import (
    TorchGramMuonAdamWPack,
    _torch_gram_newton_schulz,
    torch_gram_newton_schulz,
)
from dev.nosorozhek.custom.triton_linear_coo import (
    TritonCOOLinearPack,
    TritonCOOLinearPackHilbert,
    TritonCOOLinearPackZ,
)
from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from dev.nosorozhek.custom.triton_muon import TritonMuonAdamWPack
from tabpackage import nn, optim

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')

PACK_SHAPES = [
    (1, 17, 33),
    (4, 65, 97),
    (64, 128, 64),
    (200, 32, 48),
]
COO_TYPES = [TritonCOOLinearPack, TritonCOOLinearPackZ, TritonCOOLinearPackHilbert]


def _gram_reference(plan, update, steps):
    regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, steps)
    fn = _torch_gram_newton_schulz if gram < regular else optim._zeropower_via_newtonschulz5
    return fn(update, steps)


@pytest.fixture(params=[False, True])
def allow_tf32(request):
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = request.param
    try:
        yield request.param
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.parametrize('pack_size,max_in_features,max_out_features', PACK_SHAPES)
@pytest.mark.parametrize('batch_size', [1, 33, 128, 1024])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, *COO_TYPES])
def test_linear_pack(
    pack_size,
    max_in_features,
    max_out_features,
    batch_size,
    dtype,
    allow_tf32,
    linear_type,
):
    torch.manual_seed(42)
    in_features = torch.randint(1, max_in_features + 1, (pack_size,)).tolist()
    out_features = torch.randint(1, max_out_features + 1, (pack_size,)).tolist()
    kwargs = {
        'in_features': in_features,
        'out_features': out_features,
        'max_in_features': max_in_features,
        'max_out_features': max_out_features,
        'pack_size': pack_size,
        'device': 'cuda',
    }
    original = nn.LinearPack(**kwargs).to(dtype)
    custom = linear_type(**kwargs).to(dtype)
    custom.load_state_dict(original.state_dict())

    source = torch.randn(
        pack_size, batch_size, max_in_features, device='cuda', dtype=dtype
    )
    original_input = source.clone().requires_grad_()
    custom_input = source.clone().requires_grad_()
    mask = (
        torch.arange(max_in_features, device='cuda')[None, None, :]
        < torch.tensor(in_features, device='cuda')[:, None, None]
    )
    # LinearPack expects padded inputs to be masked by its caller.
    expected = original(original_input * mask)
    actual = custom(custom_input * mask)
    gradient = torch.randn(
        pack_size, batch_size, 2 * max_out_features, device='cuda', dtype=dtype
    )[..., ::2]
    expected.backward(gradient)
    actual.backward(gradient)

    full_precision = dtype == torch.float32 and not allow_tf32
    rtol, atol = (1e-4, 2e-4) if full_precision else (0.01, 0.02)
    for value, reference in (
        (actual, expected),
        (custom_input.grad, original_input.grad),
        (custom.bias.grad, original.bias.grad),
    ):
        torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)
    # Reduced-precision batch reductions need a larger absolute tolerance.
    reduction_tolerance = 0.003 if dtype == torch.float32 and allow_tf32 else 0.002
    weight_atol = (
        atol if full_precision else max(atol, reduction_tolerance * batch_size**0.5)
    )
    torch.testing.assert_close(
        custom.weight.grad, original.weight.grad, rtol=rtol, atol=weight_atol
    )


@pytest.mark.parametrize('pack_size,max_in_features,max_out_features', PACK_SHAPES)
@pytest.mark.parametrize('newton_schulz_steps', [1, 5])
@pytest.mark.parametrize('algorithm', ['standard', 'gram'])
def test_muon_pack(
    pack_size, max_in_features, max_out_features, newton_schulz_steps, algorithm
):
    torch.manual_seed(42)
    in_features = torch.randint(1, max_in_features + 1, (pack_size,)).tolist()
    out_features = torch.randint(1, max_out_features + 1, (pack_size,)).tolist()
    kwargs = {
        'in_features': in_features,
        'out_features': out_features,
        'max_in_features': max_in_features,
        'max_out_features': max_out_features,
        'pack_size': pack_size,
        'device': 'cuda',
    }
    original = nn.LinearPack(**kwargs)
    custom = nn.LinearPack(**kwargs)
    custom.load_state_dict(original.state_dict())
    optimizers = [
        cls(
            [
                cls.make_muon_parameter_group(layer),
                {'params': [layer.bias]},
            ],
            adamw_lr=0.001,
            muon_lr=0.01,
            weight_decay=0.01,
            muon_newton_schulz_steps=newton_schulz_steps,
            muon_skip_zero_updates=False,
            allow_inplace_grad_mutation=False,
            pack_size=pack_size,
            **(
                {'newton_schulz_algorithm': algorithm}
                if cls is TritonMuonAdamWPack
                else {}
            ),
        )
        for cls, layer in (
            (
                TorchGramMuonAdamWPack if algorithm == 'gram' else optim.MuonAdamWPack,
                original,
            ),
            (TritonMuonAdamWPack, custom),
        )
    ]
    if algorithm == 'gram':
        plan = GramNewtonSchulz(custom, custom.weight.device, (64, 64, 64, 4, 2))
        optimizers[0]._zeropower_via_newtonschulz5 = (
            lambda update, steps: _gram_reference(plan, update, steps)
        )
    rows = torch.arange(max_out_features, device='cuda')[None, :, None]
    columns = torch.arange(max_in_features, device='cuda')[None, None, :]
    mask = (rows < torch.tensor(out_features, device='cuda')[:, None, None]) & (
        columns < torch.tensor(in_features, device='cuda')[:, None, None]
    )
    for _ in range(3):
        gradient = torch.randn_like(original.weight) * mask
        bias_gradient = torch.randn_like(original.bias)
        original_before = original.weight.detach().clone()
        custom_before = custom.weight.detach().clone()
        for layer, optimizer in zip((original, custom), optimizers, strict=True):
            layer.weight.grad = gradient.clone()
            layer.bias.grad = bias_gradient.clone()
            optimizer.step()
        # BF16 Newton-Schulz arithmetic can round differently across GEMM kernels.
        torch.testing.assert_close(
            custom.weight - custom_before,
            original.weight - original_before,
            rtol=0.05,
            atol=2e-4,
        )
        torch.testing.assert_close(custom.bias, original.bias, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizers[1].state[custom.weight]['muon_momentum_buffer'],
            optimizers[0].state[original.weight]['muon_momentum_buffer'],
            rtol=0,
            atol=0,
        )
    assert custom in optimizers[1]._plans


@pytest.mark.parametrize('shape', [(1, 17, 33), (4, 65, 17), (64, 32, 48), (4, 33, 33)])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('steps', [0, 1, 2, 3, 5])
@pytest.mark.parametrize('layout', ['slice', 'transpose'])
def test_gram_newton_schulz(shape, dtype, steps, layout):
    torch.manual_seed(42)
    count, rows, columns = shape
    in_features = torch.randint(1, columns + 1, (count,)).tolist()
    out_features = torch.randint(1, rows + 1, (count,)).tolist()
    module = nn.LinearPack(
        in_features=in_features,
        out_features=out_features,
        max_in_features=columns,
        max_out_features=rows,
        pack_size=count,
        device='cuda',
    )
    if layout == 'slice':
        update = torch.randn(count, rows, columns * 2, device='cuda', dtype=dtype)[
            ..., ::2
        ]
    else:
        update = torch.randn(count, columns, rows, device='cuda', dtype=dtype).mT
    mask = (
        torch.arange(rows, device='cuda')[None, :, None]
        < torch.tensor(out_features, device='cuda')[:, None, None]
    ) & (
        torch.arange(columns, device='cuda')[None, None, :]
        < torch.tensor(in_features, device='cuda')[:, None, None]
    )
    update.masked_fill_(~mask, 0)
    if count > 1:
        update[0].zero_()
    before = update.clone()
    plan = GramNewtonSchulz(module, module.weight.device, (32, 32, 32, 4, 2))
    expected = _gram_reference(plan, update, steps)
    actual = plan(update, steps)
    regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, steps)
    expected_dtype = torch.float16 if gram < regular else torch.bfloat16
    assert actual.dtype == expected.dtype == expected_dtype
    torch.testing.assert_close(
        actual, expected, rtol=0.01, atol=0.02 if steps == 5 else 0.002
    )
    error = (actual.float() - expected.float()).flatten(1).norm(dim=1)
    reference_norm = expected.float().flatten(1).norm(dim=1).clamp_min(1e-7)
    assert (error / reference_norm).max() < 0.03
    torch.testing.assert_close(update, before, rtol=0, atol=0)
    assert not actual.masked_select(~mask).any()
    if count > 1:
        assert not actual[0].any()


@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, *COO_TYPES])
@pytest.mark.parametrize(
    'mutation',
    ['buffers', 'state_dict', 'replace', 'remove', 'select', 'inference'],
)
def test_coo_layout_changes(linear_type, mutation):
    torch.manual_seed(42)
    kwargs = dict(
        in_features=[3, 8], out_features=[2, 9], pack_size=2, device='cuda'
    )
    original = nn.LinearPack(**kwargs)
    custom = linear_type(**kwargs)
    custom.load_state_dict(original.state_dict())

    def check():
        source = torch.randn(
            custom.pack_size, 7, 8, device='cuda'
        )
        source *= (
            torch.arange(8, device='cuda')[None, None, :]
            < custom.in_features[:, None, None]
        )
        with torch.autocast('cuda', dtype=torch.bfloat16):
            expected = original(source)
            actual = custom(source)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.02)
        return actual

    check()
    idx = torch.tensor([0], device='cuda')
    if mutation == 'buffers':
        for module in (original, custom):
            module.in_features = nn.BufferPack(module.in_features.flip(0))
            module.out_features = nn.BufferPack(module.out_features.flip(0))
    elif mutation == 'state_dict':
        state = original.state_dict()
        state['in_features'] = state['in_features'].flip(0)
        state['out_features'] = state['out_features'].flip(0)
        for module in (original, custom):
            module.load_state_dict(state)
    elif mutation == 'replace':
        for module in (original, custom):
            module.replace(pack_idx=idx, in_features=[7], out_features=[8])
        custom.load_state_dict(original.state_dict())
    elif mutation == 'remove':
        for module in (original, custom):
            module.remove(pack_idx=idx)
    elif mutation == 'select':
        original.eval()
        custom.eval()
        idx = torch.tensor([1, 0], device='cuda')
        with original.temporarily_select(pack_idx=idx):
            with custom.temporarily_select(pack_idx=idx):
                check()
    else:
        custom._invalidate_prefix_sums()
        with torch.inference_mode():
            check()
    actual = check()
    actual.sum().backward()
    assert custom.weight.grad is not None
    in_sizes = custom._get_prefix_sums(7)[0]
    assert in_sizes.tolist() == [custom.max_in_features] * custom.pack_size
    assert len(custom._prefix_cache) == 1
    if isinstance(custom, TritonCOOLinearPack):
        assert len(custom._coo_cache) == 1
        assert custom._coo_specs(7)[2][2].tolist() == in_sizes.tolist()


@pytest.mark.parametrize('linear_type', COO_TYPES)
@pytest.mark.parametrize('field,value', [('in_features', 9), ('out_features', 0)])
def test_coo_rejects_invalid_sizes(linear_type, field, value):
    module = linear_type(in_features=[3, 8], out_features=[2, 9], pack_size=2)
    getattr(module, field)[0] = value
    with pytest.raises(ValueError, match='feature counts'):
        module._coo_specs(7)


@pytest.mark.parametrize('linear_type', COO_TYPES)
def test_coo_no_bias_strided_input(linear_type):
    torch.manual_seed(42)
    kwargs = dict(
        in_features=17, out_features=33, bias=False, pack_size=4, device='cuda'
    )
    original = nn.LinearPack(**kwargs)
    custom = linear_type(**kwargs)
    custom.load_state_dict(original.state_dict())
    source = torch.randn(4, 17, 7, device='cuda').mT
    x = source.detach().requires_grad_()
    y = source.detach().requires_grad_()
    expected = original(x)
    actual = custom(y)
    expected.sum().backward()
    actual.sum().backward()
    for value, reference in (
        (actual, expected),
        (y.grad, x.grad),
        (custom.weight.grad, original.weight.grad),
    ):
        torch.testing.assert_close(value, reference, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize('swizzle', ['row', 'z', 'hilbert'])
def test_coo_tile_coverage(swizzle):
    rows, columns = [1, 65, 4096], [129, 1, 1]
    coordinates = _tile_coordinates(rows, columns, 64, 64, swizzle, torch.device('cpu'))
    actual = list(zip(*(t.tolist() for t in coordinates)))
    expected = [
        (matrix, row, column)
        for matrix, (m, n) in enumerate(zip(rows, columns))
        for row in range((m + 63) // 64)
        for column in range((n + 63) // 64)
    ]
    assert sorted(actual) == sorted(expected)
    if swizzle == 'hilbert':
        coordinates = _tile_coordinates([2], [2], 1, 1, swizzle, torch.device('cpu'))
        assert list(zip(*(t.tolist() for t in coordinates))) == [
            (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)
        ]


@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, *COO_TYPES])
@pytest.mark.parametrize('amp_dtype', [None, torch.bfloat16, torch.float16])
def test_linear_interleaved_embeddings(linear_type, amp_dtype):
    torch.manual_seed(42)
    embeddings = [
        nn.CosineEmbeddingsPack(
            n_features=2, d_embedding=[2, 4], init_scale=1.0, pack_size=2
        ).cuda()
        for _ in range(2)
    ]
    layers = [
        cls(in_features=[4, 8], out_features=1, pack_size=2, device='cuda')
        for cls in (nn.LinearPack, linear_type)
    ]
    with torch.no_grad():
        for embedding, layer in zip(embeddings, layers):
            embedding.weight.zero_()
            embedding.bias.zero_()
            embedding.elementwise_affine_weight.fill_(1)
            embedding.elementwise_affine_bias.zero_()
            layer.weight.fill_(1)
            layer.bias.zero_()
    inputs = [torch.ones(2, 3, 2, device='cuda', requires_grad=True) for _ in layers]
    context = (
        contextlib.nullcontext()
        if amp_dtype is None
        else torch.autocast('cuda', dtype=amp_dtype)
    )
    with context:
        outputs = [
            layer(embedding(source).flatten(-2))
            for layer, embedding, source in zip(layers, embeddings, inputs)
        ]
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    torch.testing.assert_close(outputs[1][0], torch.full_like(outputs[1][0], 4))
    gradient = torch.randn_like(outputs[0])
    for output in outputs:
        output.backward(gradient)
    pairs = [
        (inputs[1].grad, inputs[0].grad),
        (layers[1].weight.grad, layers[0].weight.grad),
        (layers[1].bias.grad, layers[0].bias.grad),
        *[
            (actual.grad, expected.grad)
            for actual, expected in zip(
                embeddings[1].parameters(), embeddings[0].parameters()
            )
        ],
    ]
    for actual, expected in pairs:
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.02)


@pytest.mark.parametrize('algorithm', ['standard', 'gram'])
@pytest.mark.parametrize('max_out', [3, 11])
@pytest.mark.parametrize('steps', [1, 5])
def test_muon_interleaved_columns(algorithm, max_out, steps):
    torch.manual_seed(42)
    layers = [
        nn.LinearPack(
            in_features=[4, 8], out_features=[2, max_out], pack_size=2, device='cuda'
        )
        for _ in range(2)
    ]
    layers[1].load_state_dict(layers[0].state_dict())
    reference_type = (
        TorchGramMuonAdamWPack if algorithm == 'gram' else optim.MuonAdamWPack
    )
    optimizers = [
        cls(
            [cls.make_muon_parameter_group(layer)],
            adamw_lr=0.001,
            muon_lr=0.01,
            weight_decay=0.01,
            muon_newton_schulz_steps=steps,
            muon_skip_zero_updates=False,
            allow_inplace_grad_mutation=False,
            support_replacement=True,
            pack_size=2,
            **(
                {'newton_schulz_algorithm': algorithm}
                if cls is TritonMuonAdamWPack else {}
            ),
        )
        for cls, layer in zip((reference_type, TritonMuonAdamWPack), layers)
    ]
    for replaced in (False, True):
        if replaced:
            idx = torch.tensor([0], device='cuda')
            for layer, optimizer in zip(layers, optimizers):
                layer.replace(pack_idx=idx, in_features=[6], out_features=[3])
                optimizer.replace(pack_idx=idx, module=layer)
            layers[1].load_state_dict(layers[0].state_dict())
            assert not optimizers[1]._plans
        if algorithm == 'gram':
            plan = GramNewtonSchulz(layers[1], layers[1].weight.device, (64, 64, 64, 4, 2))
            optimizers[0]._zeropower_via_newtonschulz5 = (
                lambda update, steps: _gram_reference(plan, update, steps)
            )
        gradient = torch.randn_like(layers[0].weight)
        gradient[0].zero_()
        columns = slice(6, 7) if replaced else slice(4, 6)
        rows = 3 if replaced else 2
        gradient[0, :rows, columns] = torch.randn_like(gradient[0, :rows, columns])
        before = [layer.weight.detach().clone() for layer in layers]
        for layer, optimizer in zip(layers, optimizers):
            layer.weight.grad = gradient.clone()
            optimizer.step()
        expected, actual = [layer.weight - old for layer, old in zip(layers, before)]
        assert expected[0, :rows, columns].abs().max() > 5e-4
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=2e-4)
        torch.testing.assert_close(
            optimizers[1].state[layers[1].weight]['muon_momentum_buffer'],
            optimizers[0].state[layers[0].weight]['muon_momentum_buffer'],
            rtol=0,
            atol=0,
        )
        plan = optimizers[1]._plans[layers[1]][1]
        axis = 0 if plan.transpose else 1
        assert plan.layouts[2][0].view(3, 2)[axis].tolist() == [8, 8]


@pytest.mark.parametrize('algorithm', ['standard', 'gram'])
def test_muon_missing_gradient(algorithm, caplog):
    layer = nn.LinearPack(in_features=8, out_features=3, pack_size=1, device='cuda')
    optimizer = TritonMuonAdamWPack(
        [TritonMuonAdamWPack.make_muon_parameter_group(layer)],
        adamw_lr=0.001,
        muon_lr=0.01,
        weight_decay=0.01,
        newton_schulz_algorithm=algorithm,
        allow_inplace_grad_mutation=False,
        pack_size=1,
    )
    before = layer.weight.detach().clone()
    optimizer.step()
    assert not optimizer.state
    assert not optimizer._plans
    torch.testing.assert_close(layer.weight, before, rtol=0, atol=0)
    assert not caplog.records

    layer.weight.grad = torch.randn_like(layer.weight)
    optimizer.step()
    layer.weight.grad = None
    before = layer.weight.detach().clone()
    momentum = optimizer.state[layer.weight]['muon_momentum_buffer'].clone()
    plan = optimizer._plans[layer]
    caplog.clear()
    optimizer.step()
    torch.testing.assert_close(layer.weight, before, rtol=0, atol=0)
    torch.testing.assert_close(
        optimizer.state[layer.weight]['muon_momentum_buffer'], momentum, rtol=0, atol=0
    )
    assert optimizer._plans[layer] is plan
    assert not caplog.records


@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, *COO_TYPES])
def test_linear_padded_input_gradient(linear_type):
    original = nn.LinearPack(
        in_features=[3, 8], out_features=[2, 9], pack_size=2, device='cuda'
    )
    with torch.no_grad():
        original.weight.fill_(1)
        original.bias.zero_()
    custom = linear_type(
        in_features=[3, 8], out_features=[2, 9], pack_size=2, device='cuda'
    )
    custom.load_state_dict(original.state_dict())
    source = torch.ones(2, 7, 8, device='cuda')
    source[0, :, 3:] = 0
    x, y = [source.clone().requires_grad_() for _ in range(2)]
    expected, actual = original(x), custom(y)
    expected.sum().backward()
    actual.sum().backward()
    assert original.weight.grad[0, :, 3:].count_nonzero() == 0
    assert x.grad[0, :, 3:].min() > 0
    assert custom._get_prefix_sums(7)[0].tolist() == [8, 8]
    for value, reference in (
        (actual, expected), (y.grad, x.grad),
        (custom.weight.grad, original.weight.grad),
        (custom.bias.grad, original.bias.grad),
    ):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.parametrize('linear_type', [TritonGroupedLinearPack, *COO_TYPES])
@pytest.mark.parametrize('activation', [torch.nn.ReLU, torch.nn.Sigmoid])
@pytest.mark.parametrize('amp_dtype', [None, torch.bfloat16, torch.float16])
def test_linear_backbone_parity(linear_type, activation, amp_dtype, monkeypatch):
    torch.manual_seed(42)

    def make_model():
        return nn.TabPack(
            n_numerical_features=2, categorical_cardinalities=[], d_out=1,
            n_blocks=[2, 3], d_block=[32, 128], dropout=0.0, pack_size=2,
            numerical_embeddings={
                'type': nn.CosineEmbeddingsPack,
                'd_embedding': [2, 4], 'init_scale': 1.0,
            },
            activation={'type': activation},
        ).cuda()

    original = make_model()
    with monkeypatch.context() as patch:
        patch.setattr(nn, 'LinearPack', linear_type)
        custom = make_model()
    custom.load_state_dict(original.state_dict())
    source = torch.randn(17, 2, device='cuda')
    x, y = [source.clone().requires_grad_() for _ in range(2)]
    context = (
        contextlib.nullcontext() if amp_dtype is None
        else torch.autocast('cuda', dtype=amp_dtype)
    )
    with context:
        expected = original(x_num=x, x_cat=None)
        actual = custom(x_num=y, x_cat=None)
    gradient = torch.randn_like(expected)
    expected.backward(gradient)
    actual.backward(gradient)
    rtol, atol = (1e-4, 2e-4) if amp_dtype is None else (0.01, 0.02)
    for value, reference in (
        (actual, expected), (y.grad, x.grad),
        *[
            (p.grad, q.grad)
            for p, q in zip(custom.parameters(), original.parameters(), strict=True)
        ],
    ):
        torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)


@pytest.mark.parametrize('columns', [32, 48, 64, 160])
@pytest.mark.parametrize('steps', [0, 1, 2, 3, 5])
def test_gram_flop_dispatch(columns, steps, monkeypatch):
    torch.manual_seed(42)
    module = nn.LinearPack(
        in_features=columns, out_features=32, pack_size=2, device='cuda'
    )
    update = torch.randn_like(module.weight)
    before = update.clone()
    calls = []
    torch_regular = optim._zeropower_via_newtonschulz5
    triton_regular = NewtonSchulz.__call__

    def reference(update, steps):
        calls.append('torch')
        return torch_regular(update, steps)

    def grouped(self, update, steps):
        calls.append('triton')
        return triton_regular(self, update, steps)

    monkeypatch.setattr(optim, '_zeropower_via_newtonschulz5', reference)
    monkeypatch.setattr(NewtonSchulz, '__call__', grouped)
    expected_torch = torch_gram_newton_schulz(update, steps)
    torch_fallback = steps <= 1 or columns <= 48
    assert calls == (['torch'] if torch_fallback else [])
    fn = torch_regular if torch_fallback else _torch_gram_newton_schulz
    torch.testing.assert_close(expected_torch, fn(update, steps), rtol=0, atol=0)
    calls.clear()

    plan = GramNewtonSchulz(module, module.weight.device, (32, 32, 32, 4, 2))
    actual = plan(update, steps)
    triton_fallback = steps <= 1 or columns == 32
    assert calls == (['triton'] if triton_fallback else [])
    expected = (torch_regular if triton_fallback else _torch_gram_newton_schulz)(update, steps)
    assert actual.dtype == (torch.bfloat16 if triton_fallback else torch.float16)
    torch.testing.assert_close(actual, expected, rtol=.01, atol=.02 if steps == 5 else .002)
    torch.testing.assert_close(update, before, rtol=0, atol=0)


@pytest.mark.parametrize('steps,ns_count,gram_count', [
    (0, 0, 0), (1, 3, 3), (2, 6, 7), (3, 9, 10), (4, 12, 14), (5, 15, 18),
])
def test_gram_flop_iteration_counts(steps, ns_count, gram_count):
    assert estimate_newton_schulz_flops((1, 1, 1), steps) == (ns_count, gram_count)


def test_gram_square_capacity_uses_active_shapes():
    module = nn.LinearPack(
        in_features=128, out_features=[32, 32], max_out_features=128,
        pack_size=2, device='cuda',
    )
    update = torch.randn_like(module.weight)
    update[:, 32:] = 0
    plan = GramNewtonSchulz(module, module.weight.device, (32, 32, 32, 4, 2))
    regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, 5)
    assert gram < regular
    actual = plan(update, 5)
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual, _torch_gram_newton_schulz(update, 5), rtol=.01, atol=.02)


def test_gram_flops_respect_prefix_sizes():
    module = nn.LinearPack(
        in_features=[32, 256], out_features=[64, 32], pack_size=2, device='cuda'
    )
    plan = GramNewtonSchulz(module, module.weight.device, (32, 32, 32, 4, 2))
    regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, 5)
    assert gram < regular
    module.enable_dense_input_optimization = True
    plan = GramNewtonSchulz(module, module.weight.device, (32, 32, 32, 4, 2))
    regular, gram = estimate_newton_schulz_flops(plan.gemm_flops, 5)
    assert regular < gram


@pytest.mark.parametrize('cols', [64, 4096])
def test_shape_aware_gram_fresh_inputs(cols):
    from dev.nosorozhek.custom.kernels.gram_newton_schulz import GramNewtonSchulz, ReplayGram

    layer = nn.LinearPack(cols, [32, 64], pack_size=2, device='cuda')
    args = (layer, layer.weight.device, (64, 64, 64, 4, 2))
    plan, eager = ReplayGram(*args), GramNewtonSchulz(*args)
    for steps in (5, 5, 1):
        update = torch.randn_like(layer.weight)
        update[0, 32:] = 0
        actual = plan(update, steps)
        torch.testing.assert_close(actual, eager(update, steps), rtol=0, atol=0)
        if cols == 64:
            assert plan._capture is None
        elif steps == 5:
            assert plan._capture is not None
