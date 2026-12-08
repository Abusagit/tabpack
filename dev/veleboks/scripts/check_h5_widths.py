"""H5 numerical checks of full-width inputs, masks, gradients and pack fallback."""

import argparse
import copy
import json
from pathlib import Path

import torch

from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from tabpackage import nn


def errors(a, b):
    a, b = a.detach().float(), b.detach().float()
    return {
        'relative_l2': float((a - b).norm() / b.norm().clamp_min(1e-12)),
        'max_abs': float((a - b).abs().max()),
    }


def check(d_in, batch, widths, bias):
    torch.manual_seed(20261203)
    reference = nn.LinearPack(d_in, widths, bias=bias, pack_size=len(widths)).cuda()
    candidate = copy.deepcopy(reference)
    candidate.__class__ = TritonGroupedLinearPack
    candidate._prefix_layout_key = None
    candidate._prefix_buffers = ()
    candidate._prefix_cache = {}
    x = torch.randn(len(widths), batch, d_in, device='cuda', requires_grad=True)
    x_candidate = x.detach().clone().requires_grad_()
    with torch.autocast('cuda', torch.bfloat16):
        y = reference(x)
        yc = candidate(x_candidate)
    gradient = torch.randn_like(y)
    y.backward(gradient)
    yc.backward(gradient)
    comparisons = {
        'output': errors(yc, y), 'input_gradient': errors(x_candidate.grad, x.grad)
    }
    parameters = zip(reference.named_parameters(), candidate.named_parameters())
    for (name, p), (_, q) in parameters:
        comparisons[name + '_gradient'] = errors(q.grad, p.grad)
        assert q.dtype == q.grad.dtype == torch.float32
    for index, width in enumerate(widths):
        assert torch.count_nonzero(yc[index, :, width:]) == 0
        assert torch.count_nonzero(candidate.weight.grad[index, width:]) == 0
        if bias:
            assert torch.count_nonzero(candidate.bias.grad[index, width:]) == 0
    assert all(value['relative_l2'] < 0.02 for value in comparisons.values()), (
        comparisons
    )
    # Selected-pack path delegates to native forward and remains identical.
    ids = torch.tensor([len(widths) - 1, 0], device='cuda')
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        torch.testing.assert_close(
            candidate(x[ids], ids), reference(x[ids], ids), rtol=0, atol=0
        )
    return {
        'd_in': d_in, 'batch': batch, 'widths': widths,
        'bias': bias, 'comparisons': comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reports = [
        check(20061, 256, [64, 128, 256, 512], True),
        check(257, 17, [32, 64], False),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'cases': reports, 'passed': True}, indent=2) + '\n')
    print(json.dumps({'passed': True, 'out': str(args.out)}), flush=True)


if __name__ == '__main__':
    main()
