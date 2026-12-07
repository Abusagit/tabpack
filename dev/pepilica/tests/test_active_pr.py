import copy

import pytest
import torch
from tabpack_experimental.grouped_fixed_optimizer import GroupedFixedMuonAdamW
from tabpack_experimental.tabpack_adapter import ActiveTabPackBackend
from tabpackage import nn as pack_nn
from tabpackage import optim
from tabpackage._training import make_optimizer_pack
from tabpackage.optim import _zeropower_via_newtonschulz5
from torch import nn
from torch.nn import functional as F

from tabpack_experimental.active_fixed_slot import ActiveFixedSlotMLP
from tabpack_experimental.grouped_mlp_block import GroupedMLPBlock


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False


def reference(block, x, active, selected):
    weight = block.weight.detach().clone().requires_grad_()
    bias = block.bias.detach().clone().requires_grad_()
    offset, bo, wo = 0, [], []
    for h, d in block.shapes:
        wo.append(offset)
        offset += h * d
    offset = 0
    for h in block.output_widths:
        bo.append(offset)
        offset += h
    pieces = []
    pos = 0
    for i in active:
        h, d = block.shapes[i]
        value = x[:, pos : pos + d]
        pos += d
        if i in selected:
            value = F.linear(
                value,
                weight[wo[i] : wo[i] + h * d].view(h, d).to(x.dtype),
                bias[bo[i] : bo[i] + h].to(x.dtype),
            )
            if block.activation == 'relu':
                value = F.relu(value)
        pieces.append(value)
    return torch.cat(pieces, dim=1), weight, bias


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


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


@cuda
@pytest.mark.parametrize('rectangular', [False, True])
@pytest.mark.parametrize('tile', [32, 64])
def test_optimizer(rectangular, tile):
    shapes = (
        ((32, 11), (64, 96), (16, 32))
        if rectangular
        else ((32, 32), (64, 64), (16, 16))
    )
    weight = nn.Parameter(
        torch.randn(sum(h * d for h, d in shapes), device='cuda') * 0.05
    )
    bias = nn.Parameter(torch.randn(sum(h for h, d in shapes), device='cuda') * 0.01)
    opt = GroupedFixedMuonAdamW(
        weight, bias, shapes, muon_lr=0.01, adamw_lr=0.001, weight_decay=0.02, tile=tile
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


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
@pytest.mark.parametrize('embeddings', [False, True])
def test_tabpack_integration(grouped_first, embeddings):
    widths = (32, 64, 16)
    depths = (3, 1, 2)
    options = {
        'n_numerical_features': 3,
        'categorical_cardinalities': [3],
        'd_out': 1,
        'n_blocks': list(depths),
        'd_block': list(widths),
        'dropout': [0.0] * 3,
        'pack_size': 3,
    }
    if embeddings:
        options['numerical_embeddings'] = {
            'type': pack_nn.CosineEmbeddingsPack,
            'd_embedding': [4, 8, 6],
            'max_d_embedding': 8,
            'init_scale': [0.1] * 3,
        }
    model = pack_nn.TabPack(**options).cuda()
    control = copy.deepcopy(model)
    opt = make_optimizer_pack(
        model,
        type=optim.MuonAdamWPack,
        muon_lr=[0.01] * 3,
        adamw_lr=[0.001] * 3,
        weight_decay=[0.02] * 3,
    )
    control_opt = make_optimizer_pack(
        control,
        type=optim.MuonAdamWPack,
        muon_lr=[0.01] * 3,
        adamw_lr=[0.001] * 3,
        weight_decay=[0.02] * 3,
    )
    hps = [
        {
            'model': {'d_block': w, 'n_blocks': d, 'dropout': 0.0},
            'optimizer': {'muon_lr': 0.01, 'adamw_lr': 0.001, 'weight_decay': 0.02},
        }
        for w, d in zip(widths, depths)
    ]
    ids = [0, 1, 2]
    backend = ActiveTabPackBackend(model, opt, ids, hps, grouped_first=grouped_first)

    def run():
        num = torch.randn(len(ids), 17, 3, device='cuda')
        cat = torch.randint(3, (len(ids), 17, 1), device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = model(num, cat)
            expected = control(num, cat)
        torch.testing.assert_close(y, expected, atol=0.04, rtol=0.04)
        y.float().sum().backward()
        expected.float().sum().backward()
        for p, q in zip(model.output.parameters(), control.output.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=0.1, rtol=0.04)
        opt.step()
        control_opt.step()
        backend.sync()
        for p, q in zip(model.parameters(), control.parameters()):
            torch.testing.assert_close(p, q, atol=0.004, rtol=0.03)
        model.zero_grad()
        control.zero_grad()
        opt.zero_grad()
        control_opt.zero_grad()

    run()
    # Remove a candidate through the same public framework mechanism as training.
    remove = torch.tensor([1], device='cuda')
    mapping = model.remove(pack_idx=remove)
    optim.optimizer_pack_remove(opt, pack_idx=remove, old_to_new_parameters=mapping)
    control_mapping = control.remove(pack_idx=remove)
    optim.optimizer_pack_remove(
        control_opt, pack_idx=remove, old_to_new_parameters=control_mapping
    )
    ids[:] = [0, 2]
    run()
    backend.remove()


def test_model_is_self_contained():
    model = ActiveFixedSlotMLP(
        (32, 64), 17, (0, 2), device='meta', input_widths=(11, 47)
    )
    assert model.input_layer.shapes == ((32, 11), (64, 47))
    assert len(model.blocks) == 2
    assert ActiveFixedSlotMLP.__bases__ == (nn.Module,)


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
