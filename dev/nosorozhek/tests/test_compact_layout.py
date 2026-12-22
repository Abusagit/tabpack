import pytest
import torch

from dev.nosorozhek.custom.compact_linear_pack import CompactGroupedLinearPack
from dev.nosorozhek.custom.compact_parameters import parameter_layout
from dev.nosorozhek.custom.kernels.compact_layout import (
    pack_from_dense,
    unpack_to_dense,
)
from dev.nosorozhek.custom.kernels.compact_muon import CompactNewtonSchulz
from dev.nosorozhek.custom.kernels.gram_newton_schulz import GramNewtonSchulz
from dev.nosorozhek.custom.kernels.newton_schulz import NewtonSchulz
from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from tabpackage import nn, optim

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
def test_compact_linear_output_and_gradients_after_replacement(dtype):
    kwargs = {
        'in_features': [19, 47, 128],
        'out_features': [17, 39, 64],
        'max_in_features': 128,
        'max_out_features': 64,
        'pack_size': 3,
        'device': 'cuda',
    }
    padded = TritonGroupedLinearPack(**kwargs)
    compact = CompactGroupedLinearPack(**kwargs)
    padded.enable_dense_input_optimization = compact.enable_dense_input_optimization = (
        True
    )
    compact.load_state_dict(padded.state_dict())
    compact.compact_parameters()
    assert compact.weight.numel() < padded.weight.numel() / 2

    indices = torch.tensor([2, 0], device='cuda')
    for change in (False, True):
        if change:
            for layer in (padded, compact):
                torch.cuda.manual_seed(45)
                layer.replace(
                    pack_idx=indices, in_features=[91, 41], out_features=[51, 31]
                )
        x = torch.randn(3, 128, 33, device='cuda').transpose(1, 2)
        x_padded = x.detach().requires_grad_()
        x_compact = x.detach().requires_grad_()
        padded.zero_grad()
        compact.zero_grad()
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            expected = padded(x_padded)
            actual = compact(x_compact)

        tol = {torch.float32: 1e-5, torch.bfloat16: 6e-3, torch.float16: 2e-3}[dtype]
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        actual.backward(grad)
        torch.testing.assert_close(x_padded.grad, x_compact.grad, atol=tol, rtol=tol)
        for p, ref in (
            (compact.weight, padded.weight),
            (compact.bias, padded.bias[:, None]),
        ):
            if p is compact.bias:
                ref_grad = padded.bias.grad[:, None]
            else:
                ref_grad = ref.grad
            for i, (r, c) in enumerate(parameter_layout(p).shapes):
                torch.testing.assert_close(
                    parameter_layout(p).matrix(p.grad, i),
                    ref_grad[i, :r, :c],
                    atol=tol,
                    rtol=tol,
                )
        packed_rows = padded.out_features.tolist()
        with torch.no_grad():
            compact_indexed = compact(x.index_select(0, indices), indices)
            torch.testing.assert_close(
                compact_indexed, compact(x)[indices], atol=1e-5, rtol=1e-5
            )
            assert len(packed_rows) == compact.pack_size


@pytest.mark.parametrize('tall', [False, True])
@pytest.mark.parametrize('gram', [False, True])
def test_compact_muon_matches_padded_gemm(tall, gram):
    m, n = (256, 32) if tall else (32, 256)
    module = CompactGroupedLinearPack(
        [n, n // 2, n // 2 + 3],
        [m, m // 2 + 1, m // 3],
        pack_size=3,
        device='cuda',
    )
    module.enable_dense_input_optimization = True
    module.compact_parameters()
    options = (64, 64, 64, 4, 2)
    compact = CompactNewtonSchulz(module, options)
    padded = (GramNewtonSchulz if gram else NewtonSchulz)(
        module, module.weight.device, options
    )
    dense = torch.randn(3, m, n, device='cuda')
    packed = pack_from_dense(dense, compact.x_layout)
    dense = unpack_to_dense(packed, compact.x_layout, dense.shape)
    actual = unpack_to_dense(
        compact(packed, 5, gram=gram), compact.x_layout, dense.shape
    )
    expected = padded(dense, 5)
    torch.testing.assert_close(actual, expected, atol=0.018, rtol=0.025)


def test_compact_optimizer_state_survives_replacement_and_removal(monkeypatch):
    from dev.nosorozhek.custom.compact_optim import CompactMuonPack

    module = CompactGroupedLinearPack(
        [16, 32, 64], [27, 29, 32], pack_size=3, device='cuda'
    )
    module.enable_dense_input_optimization = True
    module.compact_parameters()
    monkeypatch.setattr(nn, 'LinearPack', CompactGroupedLinearPack)
    opt = CompactMuonPack(
        [CompactMuonPack.make_muon_parameter_group(module), {'params': [module.bias]}],
        adamw_lr=[0.001, 0.002, 0.003],
        muon_lr=[0.01, 0.02, 0.03],
        weight_decay=0.1,
        pack_size=3,
        support_replacement=True,
        allow_inplace_grad_mutation=True,
    )
    module(torch.randn(3, 8, 64, device='cuda')).sum().backward()
    opt.step()
    opt.zero_grad()
    weight = module.weight
    state = opt.state[weight]['muon_momentum_buffer']
    survivor = parameter_layout(weight).matrix(state, 2).clone()

    idx = torch.tensor([1], device='cuda')
    module.replace(pack_idx=idx, in_features=[35], out_features=[16])
    opt.replace(pack_idx=idx, module=module)
    assert module.weight is not weight
    assert opt.param_groups[0]['params'] == [module.weight]
    weight = module.weight
    state = opt.state[weight]['muon_momentum_buffer']
    assert parameter_layout(weight).matrix(state, 1).count_nonzero().item() == 0
    torch.testing.assert_close(parameter_layout(weight).matrix(state, 2), survivor)

    old_to_new = module.remove(pack_idx=idx)
    optim.optimizer_pack_remove(opt, pack_idx=idx, old_to_new_parameters=old_to_new)
    assert module.pack_size == 2
    state = opt.state[module.weight]['muon_momentum_buffer']
    torch.testing.assert_close(
        parameter_layout(module.weight).matrix(state, 1), survivor
    )
    module(torch.randn(2, 8, 64, device='cuda')).sum().backward()
    opt.step()
