import copy
from contextlib import ExitStack

import pytest
import torch

from dev.pepilica.tests.helpers import (
    _make_tabpack_pair,
    _optimizer_snapshot,
    cuda,
)
from tabpackage import optim


def _fp32_bias_reference(layer, args, output):
    x, idx = args
    weight, bias, widths = layer.weight, layer.bias, layer.out_features
    if idx is not None:
        weight, bias, widths = weight[idx], bias[idx], widths[idx]
    with torch.autocast('cuda', enabled=False):
        dot = torch.bmm(x.bfloat16().float(), weight.bfloat16().float().transpose(1, 2))
        y = (dot + bias[:, None]).to(output.dtype)
    mask = torch.arange(y.size(-1), device=y.device) < widths[:, None]
    return y * mask[:, None]


@cuda
@pytest.mark.parametrize('failure', ['invalid_gradient', 'gram_allocation'])
def test_adapter_preflight_failure_leaves_state_unchanged(monkeypatch, failure):
    model, opt, backend, _, _ = _make_tabpack_pair(
        True, False, newton_schulz_algorithm='gram', gram_split_k=2
    )
    backend.sync()
    grouped = backend.grouped_optimizers
    for p in model.output.parameters():
        p.grad = torch.ones_like(p)
    for g in grouped:
        g.weight.grad = torch.ones_like(g.weight)
        g.bias.grad = torch.ones_like(g.bias)

    def snapshot():
        return (
            copy.deepcopy(model.state_dict()),
            copy.deepcopy(opt.state_dict()),
            [_optimizer_snapshot(g) for g in grouped],
        )

    def fail_allocation(active):
        raise torch.OutOfMemoryError('simulated Gram allocation failure')

    before = snapshot()
    if failure == 'invalid_gradient':
        bias = grouped[-1].bias
        bias.grad = torch.ones(2 * bias.numel(), device=bias.device)[::2]
        with pytest.raises(ValueError, match='contiguous dense'):
            opt.step()
    else:
        gram = grouped[0]._gram_iteration
        monkeypatch.setattr(gram, 'make_tasks', fail_allocation)
        with pytest.raises(torch.OutOfMemoryError, match='Gram allocation'):
            opt.step()
    torch.testing.assert_close(snapshot(), before, rtol=0, atol=0)
    assert not backend.dirty
    backend.remove()


@cuda
def test_adapter_sync_after_interrupted_step(monkeypatch):
    model, opt, backend, _, _ = _make_tabpack_pair(True, False)
    backend.sync()
    first, *_, last = backend.grouped_optimizers
    native_bias = model.backbone.blocks[0].linear.bias[0, :32]
    before = native_bias.detach().clone()

    def interrupt(*args):
        raise RuntimeError('interrupted final block')

    def closure():
        first.bias.grad = torch.ones_like(first.bias)
        last.bias.grad = torch.ones_like(last.bias)

    monkeypatch.setattr(last, '_apply_step', interrupt)
    with pytest.raises(RuntimeError, match='interrupted final block'):
        opt.step(closure)
    assert backend.dirty
    assert not torch.equal(before, first.bias[:32].cpu())
    backend.remove()
    torch.testing.assert_close(native_bias, first.bias[:32].cpu(), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
@pytest.mark.parametrize('embeddings', [False, True])
@pytest.mark.parametrize('reference_mode', ['native', 'fp32_bias'])
def test_tabpack_integration(grouped_first, embeddings, reference_mode):
    model, opt, backend, control, control_opt = _make_tabpack_pair(
        grouped_first, embeddings
    )
    assert backend.direct_input is (grouped_first and not embeddings)
    ids = backend.ids

    def run():
        num = torch.randn(len(ids), 17, 3, device='cuda')
        cat = torch.randint(3, (len(ids), 17, 1), device='cuda')
        with ExitStack() as hooks, torch.autocast('cuda', dtype=torch.bfloat16):
            if reference_mode == 'fp32_bias':
                for block in control.backbone.blocks[0 if grouped_first else 1 :]:
                    hooks.enter_context(
                        block.linear.register_forward_hook(_fp32_bias_reference)
                    )
            y = model(num, cat)
            expected = control(num, cat)
        torch.testing.assert_close(y, expected, atol=0.04, rtol=0.04)
        y.float().sum().backward()
        expected.float().sum().backward()
        for p, q in zip(
            model.output.parameters(), control.output.parameters(), strict=True
        ):
            torch.testing.assert_close(p.grad, q.grad, atol=0.1, rtol=0.04)
        opt.step()
        control_opt.step()
        backend.sync()

        # Native autocast can change ReLU gates. Compare its actual predictions
        # after both updates, and check every parameter with matched rounding.
        if reference_mode == 'native':
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                torch.testing.assert_close(
                    model(num, cat), control(num, cat), atol=0.04, rtol=0.04
                )
            actual, reference = model.output, control.output
        else:
            actual, reference = model, control
        for p, q in zip(actual.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q.to(p.device), atol=0.004, rtol=0.03)

    run()
    model.zero_grad()
    control.zero_grad()
    opt.zero_grad()
    control_opt.zero_grad()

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

    # Zero gradients still advance Adam, while missing gradients skip the update.
    if grouped_first:
        opt.zero_grad(False)
    else:
        opt.zero_grad(set_to_none=False)
    grouped = backend.grouped_optimizers
    params = list(model.output.parameters()) + [
        p for g in grouped for p in (g.weight, g.bias)
    ]
    assert all(p.grad is not None and not p.grad.any() for p in params)
    steps = [g.bias_steps[0].item() for g in grouped]
    opt.step()
    assert [g.bias_steps[0].item() for g in grouped] == [s + 1 for s in steps]
    opt.zero_grad()
    assert all(p.grad is None for p in params)
    opt.step()
    assert [g.bias_steps[0].item() for g in grouped] == [s + 1 for s in steps]

    backend.remove()
    assert model.backbone.forward == backend.original_forward
    assert opt.step == backend.original_step
    assert opt.zero_grad == backend.original_zero
    assert not backend.dirty
    assert not (backend.cache or backend.input_transfers)


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
def test_depth_aware_optimizer_after_removing_owner(grouped_first):
    model, opt, backend, _, _ = _make_tabpack_pair(grouped_first, False)
    first, second = backend.grouped_optimizers[-2:]
    assert first.widths == (32, 16)
    assert first.momentum.numel() == 32**2 + 16**2
    assert first.exp_avg.numel() == 32 + 16
    assert second.widths == (32,)
    before = _optimizer_snapshot(second)
    # Only candidate 2 still owns a square block. Its layer-local slot is 1.
    remove = torch.tensor([0], device='cuda')
    mapping = model.remove(pack_idx=remove)
    optim.optimizer_pack_remove(opt, pack_idx=remove, old_to_new_parameters=mapping)
    backend.ids[:] = [1, 2]
    for g in (first, second):
        g.bias.grad = torch.ones_like(g.bias)
    opt.step()
    assert first.bias_steps.tolist() == [0, 1]
    torch.testing.assert_close(_optimizer_snapshot(second), before, rtol=0, atol=0)
    backend.sync()
    torch.testing.assert_close(
        model.backbone.blocks[1].linear.bias[1, :16],
        first.bias[32:].cpu(),
        rtol=0,
        atol=0,
    )
    backend.remove()


@pytest.mark.parametrize(
    'config',
    [{}, {'compile_model': True}, {'compile_optimizer_muon_newton_schulz': True}],
)
def test_native_runner_metadata_and_teardown(tmp_path, monkeypatch, config):
    import json

    from common import run
    from dev.pepilica.scripts import active_variants
    from tabpackage import _training

    original = _training.pack_remove
    variants = run.VARIANTS.copy()

    def run_native(argv):
        assert _training.pack_remove is not original
        run.VARIANTS['native'](
            {'n_models': 1, 'per_model_hyperparameters': [{'model': {'d_block': 32}}]}
        )
        return {'config': config}

    monkeypatch.setattr(run, 'main', run_native)
    args = ['--variant', 'native', '--out', str(tmp_path)]
    active_variants.main(args)
    metadata = json.loads((tmp_path / 'backend.json').read_text())
    assert metadata['compile_flags'] == {
        key: config.get(key, False) for key in run.COMPILE_KEYS
    }
    assert metadata['torch_compile'] is any(config.values())
    assert metadata['direct_input'] is False
    assert not metadata['host_mirrors']
    assert not metadata['skip_inference_masks']
    assert metadata['checkpoint_storage'] == 'padded'
    assert _training.pack_remove is original
    assert run.VARIANTS == variants

    def fail(argv):
        raise RuntimeError('training failed')

    monkeypatch.setattr(run, 'main', fail)
    with pytest.raises(RuntimeError, match='training failed'):
        active_variants.main(args)
    assert _training.pack_remove is original
    assert run.VARIANTS == variants
