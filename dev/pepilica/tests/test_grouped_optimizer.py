import pytest
import torch
from tabpack_experimental.grouped_fixed_optimizer import GroupedFixedMuonAdamW
from tabpack_experimental.grouped_mlp_block import GroupedMLPBlock
from tabpack_experimental.split_k_gram import SplitKGram
from torch import nn

from dev.pepilica.tests.helpers import _optimizer_snapshot, cuda
from tabpackage.optim import _zeropower_via_newtonschulz5


@cuda
@pytest.mark.parametrize(
    ('rectangular', 'gram_split_k'),
    [
        pytest.param(False, 1, id='square-unsplit'),
        pytest.param(True, 1, id='rectangular-unsplit'),
        pytest.param(True, 2, id='rectangular-split-2'),
        pytest.param(True, 4, id='rectangular-split-4'),
    ],
)
@pytest.mark.parametrize('tile', [32, 64])
def test_standard_muon_matches_pytorch(rectangular, tile, gram_split_k):
    shapes = (
        ((32, 113), (64, 96), (129, 17))
        if rectangular
        else ((32, 32), (64, 64), (16, 16))
    )
    weight = nn.Parameter(
        torch.randn(sum(h * d for h, d in shapes), device='cuda') * 0.05
    )
    bias = nn.Parameter(torch.randn(sum(h for h, d in shapes), device='cuda') * 0.01)
    opt = GroupedFixedMuonAdamW(
        weight,
        bias,
        shapes,
        muon_lr=0.01,
        adamw_lr=0.001,
        weight_decay=0.02,
        tile=tile,
        gram_split_k=gram_split_k,
    )
    rw = weight.detach().clone()
    rb = bias.detach().clone()
    momentum = torch.zeros_like(rw)
    m = torch.zeros_like(rb)
    v = torch.zeros_like(rb)
    active = (2, 0)
    for step in range(1, 4):
        grad = torch.randn_like(rw)
        gb = torch.randn_like(rb)
        wo = bo = 0
        for i, (h, d) in enumerate(shapes):
            if i in active:
                ws = slice(wo, wo + h * d)
                bs = slice(bo, bo + h)
                momentum[ws].lerp_(grad[ws], 0.05)
                update = grad[ws].lerp(momentum[ws], 0.95).view(1, h, d)
                update = _zeropower_via_newtonschulz5(update, 5).float().flatten()
                rw[ws].mul_(1 - 0.01 * 0.02).add_(
                    update, alpha=-0.01 * max(1, h / d) ** 0.5
                )
                m[bs].lerp_(gb[bs], 0.1)
                v[bs].mul_(0.999).addcmul_(gb[bs], gb[bs], value=0.001)
                rb[bs].addcdiv_(
                    m[bs],
                    v[bs].sqrt() / (1 - 0.999**step) ** 0.5 + 1e-8,
                    value=-0.001 / (1 - 0.9**step),
                )
            wo += h * d
            bo += h
        weight.grad = grad
        bias.grad = gb
        opt.step(active)
    torch.testing.assert_close(weight, rw, atol=0.002, rtol=0.02)
    torch.testing.assert_close(bias, rb, atol=1e-6, rtol=1e-5)
    assert opt.bias_steps.tolist() == [3, 0, 3]
    state = opt.state_dict()
    opt.load_state_dict(state)


def _make_optimizer_for_step_test(rectangular, split_k=1, algorithm='standard'):
    inputs = (65, 128) if rectangular else (16, 32)
    block = GroupedMLPBlock(inputs, (16, 32), device='cuda')
    opt = GroupedFixedMuonAdamW(
        block.weight,
        block.bias,
        block.shapes,
        muon_lr=0.01,
        adamw_lr=0.001,
        weight_decay=0.02,
        gram_split_k=split_k,
        newton_schulz_algorithm=algorithm,
    )
    for p in block.parameters():
        p.grad = torch.randn_like(p)
    return opt


@cuda
@pytest.mark.parametrize('rectangular', [False, True])
@pytest.mark.parametrize('invalid', ['weight', 'bias'])
def test_invalid_gradient_preserves_optimizer_state(rectangular, invalid):
    opt = _make_optimizer_for_step_test(rectangular)
    p = getattr(opt, invalid)
    p.grad = torch.ones(p.numel() * 2, device=p.device)[::2]
    before = _optimizer_snapshot(opt)
    with pytest.raises(ValueError, match='contiguous dense'):
        opt.step((0, 1))
    torch.testing.assert_close(_optimizer_snapshot(opt), before, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize('rectangular', [False, True])
def test_norm_partials_use_rounded_updates(rectangular):
    opt = _make_optimizer_for_step_test(rectangular)
    opt.weight.grad.fill_(1)
    opt.step((1, 0))

    # With zero initial momentum, the first Nesterov update is 1 - momentum**2.
    update = (1 - opt.hyper[:, 3].square()).bfloat16().float()
    expected = torch.stack(
        [
            min(2048, h * d - start) * update[i].square()
            for i, (h, d) in enumerate(opt.shapes)
            for start in range(0, h * d, 2048)
        ]
    )
    torch.testing.assert_close(opt.partials, expected, rtol=0, atol=0)


@cuda
def test_split_k_workspace_growth_and_reuse(monkeypatch):
    opt = _make_optimizer_for_step_test(True, split_k=2)
    opt.step((0,))
    before = _optimizer_snapshot(opt)

    def fail_allocation(self):
        raise torch.OutOfMemoryError('simulated allocation failure')

    with monkeypatch.context() as patch:
        patch.setattr(SplitKGram, 'empty_workspace', fail_allocation)
        with pytest.raises(torch.OutOfMemoryError):
            opt.step((0, 1))
        torch.testing.assert_close(_optimizer_snapshot(opt), before, rtol=0, atol=0)
        opt.step((0,))

    opt.step((0, 1))
    monkeypatch.setattr(SplitKGram, 'empty_workspace', fail_allocation)
    opt.step((1,))
    opt.step((0, 1))


@cuda
def test_gram_route_cache_survives_failed_rebuild(monkeypatch):
    opt = _make_optimizer_for_step_test(True, split_k=2, algorithm='gram')
    opt.step((0,))
    before = _optimizer_snapshot(opt)

    def fail_allocation(active):
        raise torch.OutOfMemoryError('simulated Gram allocation failure')

    with monkeypatch.context() as patch:
        patch.setattr(opt._gram_iteration, 'make_tasks', fail_allocation)
        with pytest.raises(torch.OutOfMemoryError, match='Gram allocation'):
            opt.step((0, 1))
        torch.testing.assert_close(_optimizer_snapshot(opt), before, rtol=0, atol=0)
        opt.step((0,))

    opt.step((0, 1))
    assert opt.bias_steps.tolist() == [3, 1]


@cuda
@pytest.mark.parametrize('rectangular', [False, True])
def test_retained_slot_reactivation(rectangular):
    widths = (32, 64, 16)
    ins = (47, 11, 33) if rectangular else widths
    member = 2
    wo = sum(h * d for h, d in zip(widths[:member], ins[:member], strict=True))
    bo = sum(widths[:member])
    ws = slice(wo, wo + widths[member] * ins[member])
    bs = slice(bo, bo + widths[member])
    block = GroupedMLPBlock(ins, widths, device='cuda', activation='identity')
    control = GroupedMLPBlock(
        (ins[member],), (widths[member],), device='cuda', activation='identity'
    )
    with torch.no_grad():
        block.bias.normal_(std=0.03)
        control.weight.copy_(block.weight[ws])
        control.bias.copy_(block.bias[bs])
    kwargs = {'muon_lr': 0.01, 'adamw_lr': 0.001, 'weight_decay': 0.02}
    opt = GroupedFixedMuonAdamW(block.weight, block.bias, block.shapes, **kwargs)
    ref = GroupedFixedMuonAdamW(control.weight, control.bias, control.shapes, **kwargs)

    def snapshot():
        state = opt.state_dict()
        return (
            block.weight[ws].detach().clone(),
            block.bias[bs].detach().clone(),
            state['momentum'][ws],
            state['exp_avg'][bs],
            state['exp_avg_sq'][bs],
            state['bias_steps'][member],
        )

    before_pause = None
    for active in ((member, 0), (0,), (0,), (0, member)):
        xs = [
            torch.randn(17, ins[i], device='cuda', dtype=torch.bfloat16) for i in active
        ]
        grads = [
            torch.randn(17, widths[i], device='cuda', dtype=torch.bfloat16)
            for i in active
        ]
        opt.zero_grad()
        y = block(torch.cat(xs, dim=1), active)
        y.backward(torch.cat(grads, dim=1))
        if member not in active:
            assert torch.count_nonzero(block.weight.grad[ws]).item() == 0
            assert torch.count_nonzero(block.bias.grad[bs]).item() == 0
            opt.step(active)
            for actual, previous in zip(snapshot(), before_pause, strict=True):
                torch.testing.assert_close(actual, previous, atol=0, rtol=0)
            continue

        j = active.index(member)
        ref.zero_grad()
        expected = control(xs[j])
        torch.testing.assert_close(
            y.split(tuple(widths[i] for i in active), dim=1)[j], expected
        )
        expected.backward(grads[j])
        torch.testing.assert_close(block.weight.grad[ws], control.weight.grad)
        torch.testing.assert_close(block.bias.grad[bs], control.bias.grad)
        opt.step(active)
        ref.step((0,))
        ref_state = ref.state_dict()
        expected_state = (
            control.weight,
            control.bias,
            ref_state['momentum'],
            ref_state['exp_avg'],
            ref_state['exp_avg_sq'],
            ref_state['bias_steps'][0],
        )
        for actual, wanted in zip(snapshot(), expected_state, strict=True):
            torch.testing.assert_close(actual, wanted)
        before_pause = snapshot()
    assert opt.bias_steps.tolist() == [4, 0, 2]


@cuda
@pytest.mark.parametrize('split_k', [2, 4])
def test_split_k_gram_products_preserve_inactive_slots(split_k):
    # Odd K tails, a matrix shorter than one K tile, and a tall matrix.
    shapes = ((37, 501), (43, 512), (9, 11), (271, 19))
    weight = nn.Parameter(torch.zeros(sum(h * d for h, d in shapes), device='cuda'))
    bias = nn.Parameter(torch.zeros(sum(h for h, _ in shapes), device='cuda'))
    opt = GroupedFixedMuonAdamW(
        weight,
        bias,
        shapes,
        muon_lr=0.01,
        adamw_lr=0.001,
        weight_decay=0.02,
        tile=32,
        gram_split_k=split_k,
    )
    x = torch.randn_like(opt.x)
    active = (3, 0, 2)
    gram = opt._plans(active)[2][0]
    workspace = gram.empty_workspace()
    workspace.fill_(float('nan'))
    out = torch.full_like(opt.a, float('nan'))
    gram.run(x, x, out, workspace=workspace)
    input_offset = gram_offset = 0
    for model, (h, d) in enumerate(shapes):
        rows, cols = sorted((h, d))
        actual = out[gram_offset : gram_offset + rows * rows].view(rows, rows)
        if model in active:
            source = x[input_offset : input_offset + h * d].view(rows, cols).float()
            torch.testing.assert_close(
                actual, (source @ source.T).to(x.dtype), rtol=0.01, atol=0.02
            )
        else:
            assert torch.isnan(actual).all().item()
        input_offset += h * d
        gram_offset += rows * rows


def _gram_ns_reference(update, steps):
    """Dense reference with FP32 products rounded to BF16 at each store."""
    transposed = update.shape[0] > update.shape[1]
    x = update.bfloat16()
    if transposed:
        x = x.T
    denom = (x.float().norm().bfloat16().float() + 1e-7).bfloat16().float()
    x = (x.float() / denom).bfloat16()
    eye = torch.eye(x.shape[0], device=x.device)
    a, b, c = 3.4445, -4.775, 2.0315
    for start, stop in ((0, min(steps, 2)), (2, steps)):
        if start >= stop:
            continue
        r = (x.float() @ x.float().T).bfloat16()
        q = None
        for step in range(start, stop):
            rf = r.float()
            z = (b * rf + c * (rf @ rf)).bfloat16().float()
            if q is None:
                q = (z + a * eye).bfloat16()
            else:
                q = (q.float() @ z + a * q.float()).bfloat16()
            if step + 1 < stop:
                rz = (rf @ z + a * rf).bfloat16().float()
                r = (rz @ z + a * rz).bfloat16()
        x = (q.float() @ x.float()).bfloat16()
    return x.T if transposed else x


@cuda
@pytest.mark.parametrize(
    ('steps', 'split_k'),
    [
        pytest.param(0, 1, id='normalize-only'),
        pytest.param(1, 1, id='one-iteration'),
        pytest.param(2, 1, id='before-restart'),
        pytest.param(5, 1, id='restart-unsplit'),
        pytest.param(5, 2, id='restart-split-2'),
        pytest.param(5, 4, id='restart-split-4'),
    ],
)
def test_gram_muon_matches_pytorch(steps, split_k):
    shapes = ((17, 113), (35, 503), (130, 29), (13, 67))
    active = (2, 0, 3)
    weight = nn.Parameter(
        torch.randn(sum(h * d for h, d in shapes), device='cuda') * 0.05
    )
    bias = nn.Parameter(torch.randn(sum(h for h, _ in shapes), device='cuda') * 0.01)
    muon_lr, adamw_lr, decay = 0.01, 0.001, 0.02
    opt = GroupedFixedMuonAdamW(
        weight,
        bias,
        shapes,
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        weight_decay=decay,
        tile=32,
        muon_newton_schulz_steps=steps,
        newton_schulz_algorithm='gram',
        gram_split_k=split_k,
    )
    initial_w, initial_b = weight.detach().clone(), bias.detach().clone()
    expected_w, expected_b = initial_w.clone(), initial_b.clone()
    expected_momentum = torch.zeros_like(weight)
    w_grad, b_grad = torch.randn_like(weight), torch.randn_like(bias)
    wo = bo = 0
    for i, (h, d) in enumerate(shapes):
        ws, bs = slice(wo, wo + h * d), slice(bo, bo + h)
        if i == 3:
            w_grad[ws] = 0
        if i in active:
            momentum = w_grad[ws] * 0.05
            expected_momentum[ws] = momentum
            update = w_grad[ws].lerp(momentum, 0.95).view(h, d)
            ortho = _gram_ns_reference(update, steps).float().reshape(-1)
            expected_w[ws].mul_(1 - muon_lr * decay).add_(
                ortho, alpha=-muon_lr * max(1, h / d) ** 0.5
            )
            expected_b[bs].addcdiv_(
                b_grad[bs], b_grad[bs].abs() + 1e-8, value=-adamw_lr
            )
        wo += h * d
        bo += h
    weight.grad, bias.grad = w_grad, b_grad
    opt.step(active)
    torch.testing.assert_close(
        weight - initial_w, expected_w - initial_w, atol=3e-5, rtol=0.01
    )
    torch.testing.assert_close(bias, expected_b, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(opt.momentum, expected_momentum)
    assert opt.bias_steps.tolist() == [1, 0, 1, 1]
