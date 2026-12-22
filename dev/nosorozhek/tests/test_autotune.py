import pytest
import torch

from dev.nosorozhek.custom.kernels.newton_schulz import NewtonSchulz
from dev.nosorozhek.custom.kernels.grouped_gemm import _grouped_gemm
from tabpackage import nn


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_gemm_autotune_rekeys_for_shape_and_reuses_selection(monkeypatch):
    monkeypatch.setattr(_grouped_gemm, 'cache', {})
    seen = set()
    for rows, columns in ((17, 65), (33, 65), (17, 65)):
        module = nn.LinearPack(columns, rows, pack_size=2, device='cuda')
        plan = NewtonSchulz(module, module.weight.device, (32, 32, 64, 4, 2))
        lhs = torch.randn(2, rows, columns, device='cuda', dtype=torch.bfloat16)
        before = lhs.clone()
        output = lhs.new_zeros(2, rows, rows)
        expected = lhs @ lhs.mT

        plan._gemm(lhs, lhs.mT, output, output, 0)

        torch.testing.assert_close(output, expected, rtol=0.01, atol=0.02)
        torch.testing.assert_close(lhs, before, rtol=0, atol=0)
        seen.add((rows, columns))
        assert len(_grouped_gemm.cache) == len(seen)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_gemm_autotune_reuses_nonzero_addend_coefficients(monkeypatch):
    monkeypatch.setattr(_grouped_gemm, 'cache', {})
    module = nn.LinearPack(65, 17, pack_size=2, device='cuda')
    plan = NewtonSchulz(module, module.weight.device, (32, 32, 64, 4, 2))
    lhs = torch.randn(2, 17, 65, device='cuda', dtype=torch.bfloat16)
    addend = lhs.new_ones(2, 17, 17)
    output = torch.empty_like(addend)
    for beta in (0.0, 0.5, 1.5):
        plan._gemm(lhs, lhs.mT, addend, output, 0, beta=beta)
        expected = (lhs.float() @ lhs.float().mT + beta * addend.float()).bfloat16()
        torch.testing.assert_close(output, expected, rtol=0.01, atol=0.02)
        assert len(_grouped_gemm.cache) == (1 if beta == 0 else 2)
    torch.testing.assert_close(addend, torch.ones_like(addend), rtol=0, atol=0)
