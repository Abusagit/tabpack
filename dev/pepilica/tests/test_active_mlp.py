import pytest
import torch
from tabpack_experimental.active_fixed_slot import ActiveFixedSlotMLP
from tabpack_experimental.grouped_mlp_block import GroupedMLPBlock
from torch import nn

from dev.pepilica.tests.helpers import cuda, reference


@cuda
@pytest.mark.parametrize('rectangular', [False, True])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('tile', [32, 64])
def test_block_gradients(rectangular, dtype, tile):
    ins = (11, 47, 32) if rectangular else (32, 64, 16)
    outs = (32, 64, 16)
    active = (2, 0)
    selected = active if rectangular else (0,)
    block = GroupedMLPBlock(ins, outs, device='cuda', tile=tile)
    with torch.no_grad():
        block.bias.normal_(std=0.03)
    x = torch.randn(
        17, sum(ins[i] for i in active), device='cuda', dtype=dtype, requires_grad=True
    )
    rx = x.detach().clone().requires_grad_()
    expected, rw, rb = reference(block, rx, active, selected)
    y = block(x, active, participating=selected)
    dy = torch.randn_like(y)
    y.backward(dy)
    expected.backward(dy)
    for actual, wanted in (
        (y, expected),
        (x.grad, rx.grad),
        (block.weight.grad, rw.grad),
        (block.bias.grad, rb.grad),
    ):
        torch.testing.assert_close(actual, wanted, atol=0.03, rtol=0.03)


@cuda
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('epilogue', ['separate', 'relu', 'relu_dropout'])
def test_direct_input_matches_packed_gradients(dtype, epilogue):
    block = GroupedMLPBlock(
        (19, 19, 19, 19),
        (32, 16, 64, 32),
        slot_ids=(0, 2, 3),
        dropout=(0.2, 0.0, 0.1, 0.5),
        epilogue=epilogue,
    )
    seed = torch.tensor(2026, device='cuda')
    for active, batch in [((3, 0), 67), ((2,), 1), ((0, 3), 67)]:
        x = torch.randn(
            len(active), batch, 19, device='cuda', dtype=dtype, requires_grad=True
        )
        packed = torch.cat(x.unbind(), dim=1)
        expected = block(packed, active, seed)
        actual = block(x, active, seed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        dy = torch.randn_like(actual)
        params = (x, block.weight, block.bias)
        torch.testing.assert_close(
            torch.autograd.grad(actual, params, dy),
            torch.autograd.grad(expected, params, dy),
            rtol=0,
            atol=0,
        )
        direct = block.prepare(batch, active, member_major=True)
        assert direct is not block.prepare(batch, active)
        assert direct is block.prepare(batch, active, member_major=True)


@cuda
@pytest.mark.parametrize('square', [True, False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_bias_gradient_with_trainable_and_frozen_weights(square, dtype):
    outputs = (67, 16, 33)
    inputs = outputs if square else (83, 11, 72)
    block = GroupedMLPBlock(inputs, outputs, activation='identity')
    active = (2, 0)
    x = torch.randn(137, inputs[2] + inputs[0], device='cuda', dtype=dtype)
    dy = torch.randint(-2, 3, (137, 100), device='cuda').to(dtype)
    sums = dy.float().sum(0)
    expected = torch.cat((sums[33:], sums.new_zeros(16), sums[:33]))
    for weight_grad, bias_grad in ((True, True), (False, True), (True, False)):
        block.zero_grad(set_to_none=True)
        block.weight.requires_grad_(weight_grad)
        block.bias.requires_grad_(bias_grad)
        block(x, active).backward(dy)
        if bias_grad:
            torch.testing.assert_close(block.bias.grad, expected, rtol=0, atol=0)
        else:
            assert block.bias.grad is None
        if weight_grad and bias_grad:
            with_bias = block.weight.grad
        elif weight_grad:
            torch.testing.assert_close(block.weight.grad, with_bias, rtol=0, atol=0)
        else:
            assert block.weight.grad is None


@cuda
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_backward_carries_skipped_columns_before_relu_and_dropout(dtype):
    widths = (17, 32, 19)
    block = GroupedMLPBlock(
        widths, widths, dropout=(1.0, 0.25, 1.0), epilogue='relu_dropout'
    )
    x = -torch.ones(17, sum(widths), device='cuda', dtype=dtype)
    x.requires_grad_()
    dy = torch.randn(sum(widths), 17, device='cuda', dtype=dtype).T
    seed = torch.tensor(19, device='cuda')
    for selected in ((1,), (), (0, 2)):
        y = block(x, (2, 1, 0), seed, participating=selected)
        (dx,) = torch.autograd.grad(y, x, dy)
        for i, grad, upstream in zip(
            (2, 1, 0), dx.split((19, 32, 17), 1), dy.split((19, 32, 17), 1), strict=True
        ):
            if i not in selected:
                torch.testing.assert_close(grad, upstream, rtol=0, atol=0)
            elif block.dropout[i] == 1:
                assert not grad.any()


@cuda
def test_direct_input_requires_matching_members():
    x = torch.randn(2, 7, 16, device='cuda', dtype=torch.bfloat16)
    layer = GroupedMLPBlock((16, 10), (32, 16))
    with pytest.raises(ValueError, match='routed members'):
        layer(x)
    with pytest.raises(ValueError, match='routed members'):
        layer(x, (0,))
    with pytest.raises(ValueError, match='uniform input widths'):
        layer.prepare(7, member_major=True)
    with pytest.raises(ValueError, match='rectangular'):
        GroupedMLPBlock((16, 16), (16, 16))(x)


@cuda
@pytest.mark.parametrize('inputs', [(16, 16), (32, 32)])
@pytest.mark.parametrize('active', [(1,), (1, 0)])
def test_fp32_bias_before_bf16_rounding(inputs, active):
    block = GroupedMLPBlock(inputs, (16, 16), device='cuda', epilogue='relu')
    with torch.no_grad():
        block.weight.fill_(1 / inputs[0])
        block.bias.fill_(-1 + 2**-12)
    x = torch.ones(3, len(active) * inputs[0], device='cuda', dtype=torch.bfloat16)
    # The dot product is exactly 1. Rounding the bias first would close the ReLU.
    y = block(x, active)
    torch.testing.assert_close(y, torch.full_like(y, 2**-12), atol=0, rtol=0)
    y.sum().backward()
    assert block.bias.grad[-16:].tolist() == [3.0] * 16


@cuda
def test_dropout_seed_and_backward():
    widths = (32, 64, 16)
    active = (2, 0, 1)
    block = GroupedMLPBlock(
        widths, widths, device='cuda', activation='identity', dropout=(0, 0.25, 1)
    )
    with torch.no_grad():
        off = 0
        for width in widths:
            block.weight[off : off + width * width].copy_(
                torch.eye(width, device='cuda').flatten()
            )
            off += width * width
    x = torch.ones(
        17, sum(widths), device='cuda', dtype=torch.bfloat16, requires_grad=True
    )
    seed = torch.tensor(19, device='cuda', dtype=torch.int64)
    y = block(x, active, seed)
    replay = block(x, active, seed)
    torch.testing.assert_close(y, replay, rtol=0, atol=0)
    y.float().sum().backward()
    torch.testing.assert_close(x.grad, y, rtol=0, atol=0)
    assert torch.count_nonzero(y[:, :16]) == 0
    assert torch.all(y[:, 16:48] == 1)


@cuda
@pytest.mark.parametrize('epilogue', ['relu', 'relu_dropout'])
@pytest.mark.parametrize('rectangular', [False, True], ids=['square', 'rectangular'])
@pytest.mark.parametrize(
    'dtype,tile,activation,dropout',
    [
        (torch.float16, 32, 'relu', (0.0, 1.0, 0.25, 0.0)),
        (torch.bfloat16, 64, 'relu', (0.0, 1.0, 0.25, 0.0)),
        (torch.bfloat16, 32, 'identity', (0.0, 1.0, 0.25, 0.0)),
        (torch.bfloat16, 64, 'relu', (1.0, 0.0, 0.0, 0.0)),
    ],
    ids=['fp16-relu', 'bf16-relu', 'identity', 'deterministic-dropout'],
)
def test_grouped_epilogue_matches_separate(
    epilogue, rectangular, dtype, tile, activation, dropout
):
    outputs = (32, 64, 17, 24)
    inputs = (11, 47, 32, 19) if rectangular else outputs
    options = {
        'device': 'cuda',
        'tile': tile,
        'activation': activation,
        'dropout': dropout,
    }
    separate = GroupedMLPBlock(inputs, outputs, **options)
    fused = GroupedMLPBlock(inputs, outputs, epilogue=epilogue, **options)
    with torch.no_grad():
        separate.bias.normal_(std=0.03)
        fused.load_state_dict(separate.state_dict())
    seed = torch.tensor(19, device='cuda', dtype=torch.int64)
    partial = (2, 0, 1)
    restored = (3, 2, 1, 0)
    routes = (
        [(partial, partial), (restored, restored)]
        if rectangular
        else [(partial, (2, 1)), (partial, ()), (restored, restored)]
    )
    for active, selected in routes:
        x = torch.randn(
            17,
            sum(inputs[i] for i in active),
            device='cuda',
            dtype=dtype,
            requires_grad=True,
        )
        reference_x = x.detach().clone().requires_grad_()
        actual = fused(x, active, seed, participating=selected)
        expected = separate(reference_x, active, seed, participating=selected)
        gradient = torch.randn_like(actual)
        actual.backward(gradient)
        expected.backward(gradient)
        for result, wanted in (
            (actual, expected),
            (x.grad, reference_x.grad),
            (fused.weight.grad, separate.weight.grad),
            (fused.bias.grad, separate.bias.grad),
        ):
            torch.testing.assert_close(result, wanted, rtol=0, atol=0)
        fused.zero_grad()
        separate.zero_grad()
    fused.eval()
    separate.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            fused(x, active), separate(x, active), rtol=0, atol=0
        )


@cuda
@pytest.mark.parametrize('first', [False, True])
def test_mlp_reference_and_repack(first):
    widths = (32, 64, 16)
    active = (2, 0, 1)
    depths = (2, 0, 1)
    inputs = (11, 47, 32) if first else widths
    model = ActiveFixedSlotMLP(
        widths,
        17,
        depths,
        device='cuda',
        dtype=torch.float32,
        input_widths=inputs if first else None,
    )
    x = torch.randn(
        17, sum(inputs), device='cuda', dtype=torch.bfloat16, requires_grad=True
    )
    rx = x.detach().clone().requires_grad_()
    want = rx
    refs = []
    if first:
        want, w, b = reference(model.input_layer, want, active, active)
        refs.append((model.input_layer, w, b))
    for layer, block in enumerate(model.blocks):
        selected = tuple(i for i in active if depths[i] > layer)
        if selected:
            want, w, b = reference(block, want, active, selected)
            refs.append((block, w, b))
    actual = model(x, active)
    dy = torch.randn_like(actual)
    actual.backward(dy)
    want.backward(dy)
    torch.testing.assert_close(actual, want, atol=0.05, rtol=0.05)
    torch.testing.assert_close(x.grad, rx.grad, atol=0.05, rtol=0.05)
    for block, w, b in refs:
        torch.testing.assert_close(block.weight.grad, w.grad, atol=0.1, rtol=0.05)
        torch.testing.assert_close(block.bias.grad, b.grad, atol=0.1, rtol=0.05)
    columns = torch.cat([actual[:, :16], actual[:, 16:48]], dim=1)
    torch.testing.assert_close(model.repack(actual, active, (2, 0)), columns)


def test_model_is_self_contained():
    model = ActiveFixedSlotMLP(
        (32, 64), 17, (0, 2), device='meta', input_widths=(11, 47)
    )
    assert model.input_layer.shapes == ((32, 11), (64, 47))
    assert len(model.blocks) == 2
    assert ActiveFixedSlotMLP.__bases__ == (nn.Module,)


def test_depth_aware_storage():
    model = ActiveFixedSlotMLP(
        (32, 64, 16), 17, (1, 0, 2), device='meta', input_widths=(11, 47, 9)
    )
    assert model.input_layer.slot_ids == (0, 1, 2)
    first, second = model.blocks
    assert first.slot_ids == (0, 2)
    assert second.slot_ids == (2,)
    assert first.weight.numel() == 32**2 + 16**2
    assert first.bias.numel() == 32 + 16
    assert second.weight.numel() == 16**2
    assert second.bias.numel() == 16
    with pytest.raises(ValueError, match='no parameter slot'):
        first.prepare(17, (0, 1), participating=(1,))
    shallow = ActiveFixedSlotMLP((32, 64), 17, (0, 0), device='meta')
    assert sum(p.numel() for p in shallow.parameters()) == 0


@cuda
@pytest.mark.parametrize('epilogue', ['separate', 'relu_dropout'])
def test_depth_aware_gradients_after_rerouting(epilogue):
    widths = (32, 64, 16)
    model = ActiveFixedSlotMLP(
        widths,
        17,
        (1, 0, 1),
        device='cuda',
        dtype=torch.float32,
        square_epilogue=epilogue,
    )
    block = model.blocks[0]
    ptr = block.weight.data_ptr()
    for active in ((2, 1, 0), (1, 2), (1,), (0, 2)):
        model.zero_grad(set_to_none=True)
        x = torch.randn(
            17,
            sum(widths[i] for i in active),
            device='cuda',
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        y = model(x, active)
        dy = torch.randn_like(y)
        y.backward(dy)
        assert block.weight.data_ptr() == ptr
        if active == (1,):
            assert y is x
            assert block.weight.grad is None and block.bias.grad is None
            continue
        rx = x.detach().clone().requires_grad_()
        expected, w, b = reference(block, rx, active, (0, 2))
        expected.backward(dy)
        torch.testing.assert_close(y, expected, atol=0.03, rtol=0.03)
        torch.testing.assert_close(x.grad, rx.grad, atol=0.03, rtol=0.03)
        torch.testing.assert_close(block.weight.grad, w.grad, atol=0.1, rtol=0.05)
        torch.testing.assert_close(block.bias.grad, b.grad, atol=0.1, rtol=0.05)
        if 0 not in active:
            assert not block.weight.grad[: 32**2].any()
            assert not block.bias.grad[:32].any()


@cuda
@pytest.mark.parametrize('epilogue', ['separate', 'relu', 'relu_dropout'])
@pytest.mark.parametrize('rectangular', [True, False])
def test_mask_free_inference(epilogue, rectangular, monkeypatch):
    widths = (32, 17)
    inputs = (11, 19) if rectangular else widths
    block = GroupedMLPBlock(
        inputs,
        widths,
        device='cuda',
        epilogue=epilogue,
        dropout=0.25,
    ).eval()
    x = torch.randn(
        33, sum(inputs), dtype=torch.bfloat16, device='cuda', requires_grad=True
    )
    active = (0, 1)
    selected = active if rectangular else (1,)
    ref, _, _ = reference(block, x, active, selected)
    masks = []
    allocate = torch.empty_like

    def record(tensor, **kwargs):
        if kwargs.get('dtype') == torch.bool:
            masks.append(tuple(tensor.shape))
        return allocate(tensor, **kwargs)

    monkeypatch.setattr(torch, 'empty_like', record)
    for context in (torch.inference_mode, torch.no_grad):
        with context():
            result = block(x, active, participating=selected)
            torch.testing.assert_close(result, ref, atol=0.01, rtol=0.01)
    assert not masks
    # eval() alone still needs the mask when a gradient is requested.
    y = block(x, active, participating=selected)
    assert masks == [tuple(y.shape)]
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x)[0],
        torch.autograd.grad(ref.sum(), x)[0],
        rtol=0.02,
        atol=0.02,
    )


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
def test_variable_batches_share_parameters_and_plans(grouped_first):
    inputs = (11, 23) if grouped_first else None
    model = ActiveFixedSlotMLP((32, 64), depths=(1, 2), input_widths=inputs)
    active = (1, 0)
    params = tuple(model.parameters())
    plans = model.prepare(active, batch=17)
    widths = inputs or model.widths
    for batch in (17, 3, 64, 17):
        padded = torch.randn(2, batch, max(widths), device='cuda', dtype=torch.bfloat16)
        x = model.pack(padded, active).requires_grad_()
        y = model.unpack(model(x, active), active)
        assert y.shape == (2, batch, 64)
        y.sum().backward()
        assert x.grad.shape == x.shape
        model.zero_grad(set_to_none=True)
    assert all(a is b for a, b in zip(params, model.parameters(), strict=True))
    assert all(
        a is b for a, b in zip(plans, model.prepare(active, batch=17), strict=True)
    )
