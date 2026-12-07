import copy

import pytest
import torch
from tabpack_experimental.active_fixed_slot import ActiveFixedSlotMLP
from tabpack_experimental.grouped_fixed_optimizer import GroupedFixedMuonAdamW
from tabpack_experimental.grouped_mlp_block import GroupedMLPBlock
from tabpack_experimental.tabpack_adapter import ActiveTabPackBackend
from torch import nn
from torch.nn import functional as F

from tabpackage import nn as pack_nn
from tabpackage import optim
from tabpackage._training import make_optimizer_pack
from tabpackage.optim import _zeropower_via_newtonschulz5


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
