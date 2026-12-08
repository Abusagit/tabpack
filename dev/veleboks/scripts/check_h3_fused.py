"""CUDA correctness checks for implicit embedding/GEMM (run only through GPU queue)."""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tabpackage import nn
from dev.veleboks.hypotheses.h3_fused import FusedFirst, eager_first, fused_tabpack_forward


def compare(actual, reference):
    a, b = actual.detach().float(), reference.detach().float()
    return {
        'relative_l2': float((a - b).norm() / b.norm().clamp_min(1e-10)),
        'max_abs': float((a - b).abs().max()),
        'finite': bool(torch.isfinite(a).all()),
    }


def first_case(p, m, f, e, n, nc, shared=False, frequency=1.):
    torch.manual_seed(491)
    x = torch.randn((1 if shared else p, m, f), device='cuda').expand(p, -1, -1).requires_grad_()
    cat = torch.randn((p, m, nc), device='cuda')
    ew = (torch.randn((p, f, e - 1), device='cuda') * frequency).requires_grad_()
    eb = torch.randn_like(ew, requires_grad=True)
    aw = torch.randn((p, f, e), device='cuda', requires_grad=True)
    ab = torch.randn_like(aw, requires_grad=True)
    w = (torch.randn((p, n, f * e + nc), device='cuda') * .05).requires_grad_()
    bias = torch.randn((p, n), device='cuda', requires_grad=True)
    dims = torch.tensor([max(2, e // 2) if i % 2 == 0 else e for i in range(p)], device='cuda')
    widths = torch.tensor([max(1, n // 2) if i % 2 == 0 else n for i in range(p)], device='cuda')
    inputs = [x, cat, ew, eb, aw, ab, w, bias]
    clones = [v.detach().clone().requires_grad_(v.requires_grad) for v in inputs]
    if shared:
        clones[0] = clones[0][:1].expand(p, -1, -1).detach().requires_grad_()
    with torch.autocast('cuda', torch.bfloat16):
        expected = eager_first(*inputs, dims, widths)
        actual = FusedFirst.apply(*clones, dims, widths)
    output = compare(actual, expected)
    assert output['finite'] and output['relative_l2'] < .001, output
    dy = torch.randn_like(expected)
    expected.backward(dy)
    actual.backward(dy)
    gradients = {}
    for i, (a, b) in enumerate(zip(clones, inputs, strict=True)):
        if a.requires_grad:
            record = compare(a.grad, b.grad)
            assert record['finite'] and record['relative_l2'] < GRAD_TOL, (i, record)
            gradients[str(i)] = record
    return {'shape': [p, m, f, e, n, nc], 'shared': shared, 'forward': output, 'gradients': gradients}


def model_case():
    torch.manual_seed(72)
    original = nn.TabPack(
        n_numerical_features=11, categorical_cardinalities=[3, 5], d_out=1,
        n_blocks=[1, 3], d_block=[16, 32], dropout=0., pack_size=2,
        numerical_embeddings={'type': nn.CosineEmbeddingsPack, 'd_embedding': [4, 8], 'init_scale': [.2, 1.]},
        forward_impl='indexed',
    ).cuda().train()
    # Initialization is all-zero affine; exercise a trained/nonzero embedding too.
    with torch.no_grad():
        original.num_module.elementwise_affine_weight.normal_(std=.2)
        original.num_module.elementwise_affine_bias.normal_(std=.1)
    candidate = copy.deepcopy(original)
    aopt = torch.optim.AdamW(original.parameters(), lr=.001)
    bopt = torch.optim.AdamW(candidate.parameters(), lr=.001)
    xn = torch.randn((2, 23, 11), device='cuda')
    xc = torch.stack((torch.randint(0, 3, (2, 23), device='cuda'), torch.randint(0, 5, (2, 23), device='cuda')), -1)
    target = torch.randn((2, 23, 1), device='cuda')
    records = []
    for step in range(3):
        aopt.zero_grad(); bopt.zero_grad()
        with torch.autocast('cuda', torch.bfloat16):
            a = original(xn, xc)
            b = fused_tabpack_forward(candidate, xn, xc)
        forward = compare(b, a)
        assert forward['finite'] and forward['relative_l2'] < .01, (step, forward)
        (a.float() - target).square().mean().backward()
        (b.float() - target).square().mean().backward()
        grads = {name: compare(dict(candidate.named_parameters())[name].grad, v.grad)
                 for name, v in original.named_parameters() if v.grad is not None}
        assert all(r['finite'] for r in grads.values())
        aopt.step(); bopt.step()
        records.append({'step': step, 'forward': forward, 'gradient_max_relative_l2': max(r['relative_l2'] for r in grads.values())})
    parameters = {name: compare(dict(candidate.named_parameters())[name], value)
                  for name, value in original.named_parameters()}
    assert max(r['relative_l2'] for r in parameters.values()) < .005, parameters
    return {'steps': records, 'parameters': parameters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['forward', 'full', 'wide', 'wide_full'], default='forward')
    ap.add_argument('--out', type=Path, default=Path('../output/h3-correctness.json'))
    args = ap.parse_args()
    from common.run import setup_torch
    setup_torch({})
    global FusedFirst, GRAD_TOL
    GRAD_TOL = 1e-6
    if args.variant == 'wide':
        from dev.veleboks.hypotheses.h3_wide import WideFirst
        from dev.veleboks.hypotheses import h3_fused
        FusedFirst = WideFirst
        h3_fused.FusedFirst = WideFirst
    if args.variant == 'wide_full':
        from dev.veleboks.hypotheses.h3_wide_full import WideFullFirst
        from dev.veleboks.hypotheses import h3_fused
        FusedFirst = WideFullFirst
        h3_fused.FusedFirst = WideFullFirst
        GRAD_TOL = 1e-5
    if args.variant == 'full':
        from dev.veleboks.hypotheses.h3_full import FusedFullFirst
        from dev.veleboks.hypotheses import h3_fused
        FusedFirst = FusedFullFirst
        h3_fused.FusedFirst = FusedFullFirst
        GRAD_TOL = 1e-5
    result = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'canonical_setup': 'common.run.setup_torch({})',
              'flags': {'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                        'allow_bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction},
              'cases': [first_case(2,19,7,8,32,5), first_case(2,31,11,4,48,0,True), first_case(2,16,612,32,512,477,frequency=3.184537808988764)],
              'model': model_case(), 'stage': args.variant}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
