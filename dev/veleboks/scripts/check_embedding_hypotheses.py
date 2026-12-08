"""Precision diagnostics for H2/H6, executed only under the shared GPU queue."""

import argparse
import copy
import json
from pathlib import Path

import torch

from dev.veleboks.hypotheses.embeddings import bf16_cosine_forward
from tabpackage import nn


def error(actual, expected):
    a, b = actual.detach().float(), expected.detach().float()
    return {
        'relative_l2': float((a - b).norm() / b.norm().clamp_min(1e-12)),
        'max_abs': float((a - b).abs().max()),
        'finite': bool(torch.isfinite(a).all()),
    }


def diagnostic(variant, init_scale, device):
    torch.manual_seed(20261203)
    reference = nn.CosineEmbeddingsPack(
        12, [4, 8, 16, 32], init_scale=init_scale, pack_size=4,
    ).to(device)
    with torch.no_grad():
        reference.elementwise_affine_weight.normal_(1, 0.1)
        reference.elementwise_affine_bias.normal_(0, 0.1)
    candidate = copy.deepcopy(reference)
    if variant == 'h2':
        candidate.forward = torch.compile(candidate.forward)
    else:
        candidate.forward = bf16_cosine_forward.__get__(candidate, type(candidate))
    source = torch.randn(4, 32, 12, device=device)
    results = []
    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (reference, candidate)
    ]
    # Selected-pack path plus the normal full-pack path; nonzero affine weights
    # avoid the uninformative all-zero outputs from initialization.
    for selected in (None, torch.tensor([3, 0], device=device)):
        x = source if selected is None else source[selected]
        x_reference = x.detach().requires_grad_()
        x_candidate = x.detach().requires_grad_()
        a = reference(x_reference, selected)
        b = candidate(x_candidate, selected)
        results.append(
            {'kind': 'output', 'selected': selected is not None, **error(b, a)}
        )
        for m in (reference, candidate):
            m.zero_grad(set_to_none=True)
        target = torch.randn_like(a)
        ((a - target).square().mean()).backward()
        ((b.float() - target).square().mean()).backward()
        results.append({
            'kind': 'input_gradient',
            'selected': selected is not None,
            **error(x_candidate.grad, x_reference.grad),
        })
        parameters = zip(reference.named_parameters(), candidate.named_parameters())
        for (name, p), (_, q) in parameters:
            assert p.dtype == q.dtype == torch.float32
            assert p.grad.dtype == q.grad.dtype == torch.float32
            results.append({
                'kind': 'gradient',
                'parameter': name,
                'selected': selected is not None,
                **error(q.grad, p.grad),
            })
        if selected is not None:
            assert torch.count_nonzero(candidate.weight.grad[1:3]) == 0
    assert all(result['finite'] for result in results)
    if variant == 'h2':
        # Same 2% relative-L2 acceptance ceiling used for mixed-precision kernel
        # comparisons; H6 deliberately reports errors instead of claiming equality.
        assert all(result['relative_l2'] < 0.02 for result in results), results
    losses = [[], []]
    for _ in range(10):
        target = torch.randn(4, 32, 12, 32, device=device)
        for index, (model, optimizer) in enumerate(
            zip((reference, candidate), optimizers)
        ):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(source)
            loss = (prediction.float() - target).square().mean()
            loss.backward()
            assert bool(torch.isfinite(loss))
            assert all(p.dtype == torch.float32 for p in model.parameters())
            optimizer.step()
            losses[index].append(float(loss.detach()))
    return {
        'variant': variant,
        'init_scale': init_scale,
        'diagnostics': results,
        'losses_reference': losses[0],
        'losses_candidate': losses[1],
        'final_state': {
            name: error(q, p)
            for (name, p), (_, q) in zip(
                reference.named_parameters(), candidate.named_parameters()
            )
        },
        'interpretation': (
            'Precision diagnostics, not a convergence or quality equivalence claim.'
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--case', '--variant', dest='variant', choices=('h2', 'h6'), required=True
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scales', type=float, nargs='+', default=[0.03, 20.0])
    args = parser.parse_args()
    reports = [diagnostic(args.variant, scale, args.device) for scale in args.scales]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps({'reports': len(reports), 'out': str(args.out)}), flush=True)


if __name__ == '__main__':
    main()
