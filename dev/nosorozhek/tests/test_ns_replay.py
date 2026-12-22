"""Regression tests for the full-pack Triton Muon graph paths."""

import pytest
import torch

from dev.nosorozhek.custom.triton_muon import TritonMuonAdamWPack
from tabpackage.nn import LinearPack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def optimizer(layer, **options):
    return TritonMuonAdamWPack(
        [TritonMuonAdamWPack.make_muon_parameter_group(layer)],
        adamw_lr=0.001,
        muon_lr=0.01,
        weight_decay=0.01,
        allow_inplace_grad_mutation=True,
        pack_size=2,
        **options,
    )


@pytest.mark.parametrize('algorithm', ['standard', 'gram'])
@pytest.mark.parametrize('rows,cols', [(64, 64), (64, 4096), (97, 17)])
def test_replay_optimizer_matches_eager(algorithm, rows, cols):
    layers = [
        LinearPack(cols, [rows // 2, rows], pack_size=2, device='cuda')
        for _ in range(2)
    ]
    layers[1].load_state_dict(layers[0].state_dict())
    opts = [
        optimizer(layer, newton_schulz_algorithm=algorithm, ns_cuda_graph=bool(i))
        for i, layer in enumerate(layers)
    ]
    capture = None
    for _ in range(3):
        grad = torch.randn_like(layers[0].weight)
        grad[0, rows // 2 :] = 0
        for opt, layer in zip(opts, layers, strict=True):
            layer.weight.grad = grad.clone()
            opt.step()
        plan = opts[1]._plans[layers[1]][1]
        assert plan._capture is not None
        if capture is not None:
            assert plan._capture is capture
        capture = plan._capture
        if algorithm == 'standard':
            assert capture[2].dtype == torch.bfloat16
        torch.testing.assert_close(layers[0].weight, layers[1].weight, rtol=0, atol=0)
        momentum = [
            opt.state[layer.weight]['muon_momentum_buffer']
            for opt, layer in zip(opts, layers, strict=True)
        ]
        torch.testing.assert_close(*momentum, rtol=0, atol=0)


def test_standard_recapture_and_zero_steps():
    from dev.nosorozhek.custom.kernels.newton_schulz import (
        NewtonSchulz,
        ReplayNewtonSchulz,
    )

    layer = LinearPack(113, 17, pack_size=2, device='cuda')
    args = (layer, layer.weight.device, (64, 64, 64, 4, 2))
    eager, plan = NewtonSchulz(*args), ReplayNewtonSchulz(*args)
    x = torch.randn_like(layer.weight)
    torch.testing.assert_close(plan(x, 0), eager(x, 0), rtol=0, atol=0)
    assert plan._capture is None
    previous = None
    for steps, dtype in [(1, torch.float32), (6, torch.float32), (6, torch.bfloat16)]:
        update = x.to(dtype)
        torch.testing.assert_close(
            plan(update, steps), eager(update, steps), rtol=0, atol=0
        )
        assert plan._capture is not previous
        previous = plan._capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.testing.assert_close(plan(update, 6), eager(update, 6), rtol=0, atol=0)
        assert plan._capture is not previous
    torch.cuda.current_stream().wait_stream(stream)


def test_replay_flags_are_exclusive():
    layer = LinearPack(64, 32, pack_size=2, device='cuda')
    with pytest.raises(ValueError, match='only one'):
        optimizer(
            layer,
            newton_schulz_algorithm='gram',
            ns_cuda_graph=True,
            gram_cuda_graph=True,
        )
