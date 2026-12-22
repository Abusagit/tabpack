"""Maps first-layer checks. Run with TRITON_INTERPRET=1 for CPU kernel tests."""

import os

import pytest
import torch

from tabpackage._kernels.config import KernelConfig


@pytest.mark.parametrize(
    'bad',
    [
        {'layout': 'active_hidden', 'direct_input': True},
        {'layout': 'active_grouped_first', 'direct_input': 1},
        {'layout': 'active_grouped_first', 'backbone_tile': 48},
        {'layout': 'active_grouped_first', 'first_optimizer_tile': 128},
        {'layout': 'padded', 'backbone_tile': 64},
    ],
)
def test_bad_options(bad):
    with pytest.raises((TypeError, ValueError)):
        KernelConfig.parse(bad)


@pytest.mark.parametrize('tile', [32, 64, 128])
def test_direct_input_gemm(tile):
    pytest.importorskip('triton')
    from tabpackage._kernels.active.fixed_slot_matrix import RectangularFixedSlotPlan

    if os.getenv('TRITON_INTERPRET') == '1':
        device = 'cpu'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        pytest.skip('requires GPU or Triton interpreter')
    # Noncontiguous original IDs, a removed member, partial tiles and actual Maps K.
    shapes = [(33, 1002), (19, 1002), (23, 1002)]
    ids = (2, 0)
    batch = 7
    plan = RectangularFixedSlotPlan(
        shapes, batch, ids, device=device, tile=(tile, tile, 32), member_major=True
    )
    torch.manual_seed(7)

    def sample(*shape):
        return torch.randint(-2, 3, shape, device=device, dtype=torch.float16)

    x = sample(len(ids), batch, 1002)
    weights = [sample(*s) for s in shapes]
    weight = torch.cat([v.flatten() for v in weights])
    y = sample(batch, plan.outputs)
    grad = sample(*y.shape)
    dx = torch.empty_like(x)
    dw = torch.zeros_like(weight)
    plan.forward.run(x, weight, y)
    plan.input_grad.run(grad, weight, dx)
    plan.weight_grad.run(grad, x, dw, round_output=True)
    grads = grad.split([shapes[i][0] for i in ids], dim=1)
    reference = torch.cat(
        [x[j].float() @ weights[i].float().T for j, i in enumerate(ids)], dim=1
    )
    torch.testing.assert_close(y.float(), reference, rtol=0, atol=0)
    expected_dw = [torch.zeros_like(v) for v in weights]
    for j, i in enumerate(ids):
        torch.testing.assert_close(
            dx[j].float(), grads[j].float() @ weights[i].float(), rtol=0, atol=0
        )
        expected_dw[i] = grads[j].T.float().matmul(x[j].float()).half()
    torch.testing.assert_close(
        dw, torch.cat([v.flatten() for v in expected_dw]), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('tile', [32, 64, 128])
def test_direct_block_matches_gather(tile):
    from tabpackage._kernels.active.active_fixed_slot import ActiveFixedSlotMLP
    from tabpackage._kernels.active.fixed_slot_matrix import FeatureColumnTransfer

    torch.manual_seed(3)
    ids = (2, 0)
    model = ActiveFixedSlotMLP(
        [128, 64, 256],
        129,
        [2, 0, 1],
        input_widths=[1002] * 3,
        device='cuda',
        dtype=torch.float32,
        dropout=[0.1, 0.0, 0.2],
        rectangular_epilogue='relu_dropout',
        square_epilogue='relu_dropout',
        tile=tile,
    )
    source = torch.randn(2, 129, 1002, device='cuda', requires_grad=True)
    transfer = FeatureColumnTransfer([list(range(1002))] * 3, ids, device='cuda')

    def exercise(x):
        torch.manual_seed(13)
        y = model(x, ids)
        return y, *torch.autograd.grad(
            y.float().square().sum(), (source, *model.parameters())
        )

    old = exercise(transfer.pack(source, torch.bfloat16))
    new = exercise(source.bfloat16())
    for orig, result in zip(old, new, strict=True):
        torch.testing.assert_close(orig, result, rtol=0, atol=0)


def test_maps_skip_compacts_only_inactive_members():
    import json

    from common.run import sample_hyperparameters
    from common.sweep import ROOT
    from tabpackage import nn, optim
    from tabpackage._training import make_optimizer_pack

    depths = [
        h['model']['n_blocks']
        for h in sample_hyperparameters(
            json.loads((ROOT / 'maps_routing.json').read_text())
        )
    ]

    def run(skip):
        torch.manual_seed(14)
        # Reproduce Maps membership with smaller matrices for a CPU correctness check.
        model = nn.TabPack(
            n_numerical_features=16,
            categorical_cardinalities=[],
            d_out=1,
            n_blocks=depths,
            d_block=16,
            dropout=0.0,
            pack_size=len(depths),
            forward_impl='indexed',
        )
        opt = make_optimizer_pack(
            model,
            type=optim.MuonAdamWPack,
            adamw_lr=0.001,
            muon_lr=0.01,
            weight_decay=0.01,
            muon_skip_zero_updates=skip,
        )
        real = opt._zeropower_via_newtonschulz5
        counts = []

        def record(x, steps):
            counts.append(x.size(0))
            return real(x, steps=steps)

        opt._zeropower_via_newtonschulz5 = record
        for _ in range(2):
            model(torch.randn(64, 8, 16), None).sum().backward()
            opt.step()
            opt.zero_grad()
        return counts, [b.linear.weight.detach() for b in model.backbone.blocks]

    full, reference = run(False)
    compact, actual = run(True)
    assert full == [64] * 8
    assert compact == [64, 45, 30, 15] * 2
    for new, old in zip(actual, reference, strict=True):
        torch.testing.assert_close(new, old)


def test_maps_plan_shapes():
    from dev.fvelikon.maps_comparison import WORKLOADS, configs

    for workload in WORKLOADS:
        settings = dict(configs(workload))
        assert len(settings) == 25
        for cfg in settings.values():
            KernelConfig.parse(cfg['kernels'])
            assert cfg['compile_model']
            assert cfg['name'] == workload
        for split in (1, 2, 4):
            ref = settings[f'standard-k{split}']
            gram = settings[f'gram-k{split}']
            assert gram == {
                **ref,
                'kernels': {**ref['kernels'], 'newton_schulz_algorithm': 'gram'},
            }


def test_tuning_matches_4096_control():
    from dev.fvelikon.maps_comparison import configs

    variants = dict(configs('maps_wide_4096'))
    assert set(variants) == {'active', 'native', 'skip', 'tuned', 'tuned-direct'}
    base = variants['active']
    for key in ('tuned', 'tuned-direct'):
        assert variants[key] == {
            **base,
            'kernels': {
                **base['kernels'],
                'backbone_autotune': True,
                'direct_input': key == 'tuned-direct',
            },
        }
        KernelConfig.parse(variants[key]['kernels'])


@pytest.mark.skipif(
    os.getenv('TRITON_INTERPRET') != '1', reason='CPU Triton interpreter'
)
@pytest.mark.parametrize('tile,warps', [(32, 4), (64, 4), (64, 8), (128, 8)])
def test_direct_autograd_cpu(tile, warps):
    from tabpackage._kernels.active.grouped_mlp_block import (
        GroupedMLPBlock,
        _GroupedLayer,
    )

    torch.manual_seed(7)
    ids = (2, 0)
    layer = GroupedMLPBlock(
        [65] * 3,
        [63, 31, 96],
        device='cpu',
        tile=tile,
        num_warps=warps,
        epilogue='relu',
    )
    x = torch.randn(2, 9, 65, dtype=torch.float16, requires_grad=True)
    grad = torch.randn(9, 159, dtype=torch.float16)

    def forward_backward(direct):
        plan = layer.prepare(9, ids, member_major=direct)
        values = x if direct else x.transpose(0, 1).reshape(9, -1).contiguous()
        y = _GroupedLayer.apply(
            values, layer.weight, layer.bias, None, plan, 'relu', False
        )
        return y, *torch.autograd.grad(y, (x, layer.weight, layer.bias), grad)

    old = forward_backward(False)
    new = forward_backward(True)
    for expected, actual in zip(old, new, strict=True):
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)


def test_autotune_config():
    for layout in ('active_grouped_first', 'active_hidden'):
        assert KernelConfig.parse(
            {'layout': layout, 'backbone_autotune': True}
        ).backbone_autotune
        assert not KernelConfig.parse({'layout': layout}).backbone_autotune
        with pytest.raises(TypeError):
            KernelConfig.parse({'layout': layout, 'backbone_autotune': 1})
    with pytest.raises(ValueError):
        KernelConfig.parse({'backbone_autotune': True})


def test_autotune_selection():
    pytest.importorskip('triton')
    from tabpackage._kernels.active.autotune import _select

    calls = []

    def launch(value):
        calls.append(value)
        return 10 if value is None else value

    for other, expected in [(10.5, None), (9.9, None), (8.2, 8.2)]:
        choice, result = _select(
            [('original', None), ('new', other)], launch, measure=lambda f: f()
        )
        assert choice == expected
        assert result['winner'] == ('original' if expected is None else 'new')
    assert calls == [None, 10.5, None, 9.9, None, 8.2]


@pytest.mark.parametrize(
    'square,member_major,batch',
    [(True, False, 128), (False, False, 11), (False, True, 9)],
)
def test_specialized_gemms(square, member_major, batch):
    pytest.importorskip('triton')
    from tabpackage._kernels.active.autotune import CANDIDATES
    from tabpackage._kernels.active.fixed_slot_matrix import RectangularFixedSlotPlan

    if os.getenv('TRITON_INTERPRET') == '1':
        device = 'cpu'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        pytest.skip('requires GPU or Triton interpreter')
    # A removed, odd-sized slot makes later weight offsets unaligned even
    # when all selected widths and all activation offsets are multiples of 64.
    shapes = (
        [(64, 64), (17, 17), (128, 128), (64, 64)]
        if square
        else [(65, 1002), (9, 1002), (128, 1002), (33, 1002)]
    )
    ids = (2, 3, 0)
    selected = (2, 0) if square else ids

    def plan(bm, bn, specialize):
        return RectangularFixedSlotPlan(
            shapes,
            batch,
            ids,
            device=device,
            tile=(bm, bn, 32),
            member_major=member_major,
            participating=selected,
            specialize=specialize,
        )

    base = plan(64, 64, False)
    torch.manual_seed(9)

    def sample(size):
        return torch.randint(-2, 3, (size,), device=device, dtype=torch.float16)

    a = sample(base.inputs * batch)
    b = sample(base.weight_size)
    dy = sample(base.outputs * batch)
    bias = sample(base.bias_size).float()

    def exercise(p, warps):
        y = torch.full_like(dy, 11)
        dx = torch.full_like(a, 12)
        dw = torch.full_like(b, 13, dtype=torch.float32)
        mask = torch.zeros_like(y, dtype=torch.bool)
        p.forward.run(a, b, y, bias=bias, relu_mask=mask, num_warps=warps)
        p.input_grad.run(dy, b, dx, num_warps=warps)
        p.weight_grad.run(dy, a, dw, round_output=True, num_warps=warps)
        return y, dx, dw, mask

    ref = exercise(base, 4)
    for bm, bn, warps in CANDIDATES:
        candidate = plan(bm, bn, True)
        if square:
            assert candidate.forward.layout[1] == 1
        for expected, actual in zip(ref, exercise(candidate, warps), strict=True):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('square', [True, False])
def test_autotune_block_cuda(square):
    from tabpackage._kernels.active.grouped_mlp_block import GroupedMLPBlock

    torch.manual_seed(97)
    widths = [64, 128, 64, 256]
    inputs = widths if square else [1002] * 4
    ids = (3, 0, 2)
    selected = (3, 2) if square else ids
    opts = {'dropout': [0.1, 0.2, 0.0, 0.35], 'epilogue': 'relu_dropout'}
    baseline = GroupedMLPBlock(inputs, widths, **opts)
    tuned = GroupedMLPBlock(
        inputs, widths, autotune=True, autotune_batch_size=128, **opts
    )
    tuned.load_state_dict(baseline.state_dict())
    x = torch.randn(
        128,
        sum(inputs[i] for i in ids),
        device='cuda',
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    seed = torch.tensor(89, device='cuda', dtype=torch.int64)

    def exercise(block, size=128):
        y = block(x[:size], ids, seed, participating=selected)
        return y, *torch.autograd.grad(y.float().sum(), (x, *block.parameters()))

    expected = exercise(baseline)
    for _ in range(2):
        for ref, result in zip(expected, exercise(tuned), strict=True):
            torch.testing.assert_close(ref, result, atol=0, rtol=0)
        plan = tuned.prepare(128, ids, selected)
        assert len(plan.gemm.results) == 3
    for ref, result in zip(exercise(baseline, 17), exercise(tuned, 17), strict=True):
        torch.testing.assert_close(ref, result, atol=0, rtol=0)
    assert not hasattr(tuned.prepare(17, ids, selected).gemm, 'results')
    assert tuned.prepare(128, ids, selected) is plan


@pytest.mark.skipif(
    os.getenv('TRITON_INTERPRET') != '1', reason='CPU Triton interpreter'
)
@pytest.mark.parametrize('square', [True, False])
def test_autotune_cached_autograd_cpu(monkeypatch, square):
    import contextlib

    from tabpackage._kernels.active import autotune
    from tabpackage._kernels.active.grouped_mlp_block import (
        GroupedMLPBlock,
        _GroupedLayer,
    )

    monkeypatch.setattr(torch.cuda, 'device', lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    calls = []
    select = autotune._select

    def choose(candidates, launch):
        # Force selection of a specialized kernel even on CPU.
        calls.append(True)
        times = iter([10, 8, 7, 9, 6])

        def measure(f):
            f()
            return next(times)

        return select(candidates, launch, measure)

    monkeypatch.setattr(autotune, '_select', choose)
    torch.manual_seed(19)
    ids = (2, 1, 0)
    selected = (2, 0) if square else ids
    widths = [64, 13, 32]
    inputs = widths if square else [35] * 3
    opts = {'dropout': [0.1, 0.3, 0.2], 'epilogue': 'relu_dropout', 'device': 'cpu'}
    blocks = [
        GroupedMLPBlock(inputs, widths, autotune=t, **opts) for t in (False, True)
    ]
    blocks[1].load_state_dict(blocks[0].state_dict())
    x = torch.randint(-2, 3, (7, sum(inputs)), dtype=torch.float16, requires_grad=True)
    grad = torch.randint(-2, 3, (7, sum(widths)), dtype=torch.float16)

    def step(block):
        plan = block.prepare(7, ids, selected)
        y = _GroupedLayer.apply(
            x, block.weight, block.bias, torch.tensor(13), plan, 'relu', True
        )
        return y, *torch.autograd.grad(y, (x, block.weight, block.bias), grad)

    baseline = step(blocks[0])
    for _ in range(2):
        for ref, result in zip(baseline, step(blocks[1]), strict=True):
            torch.testing.assert_close(ref, result, atol=0, rtol=0)
        assert len(calls) == 3
