"""Canonical first-layer shapes: compact forward/backward and NS correctness."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from common.run import setup_torch
from dev.veleboks.hypotheses import h4_compact as h4
from dev.veleboks.hypotheses.check_h4_compact import set_variant
from tabpackage import nn
from tabpackage._muon_grouped import GroupedNewtonSchulz


def error(actual, reference):
    actual = actual.float()
    reference = reference.float()
    delta = actual - reference
    norm = reference.norm().item()
    diffnorm = delta.norm().item()
    return {
        'relative_l2': diffnorm / max(norm, 1e-12),
        'reference_l2': norm,
        'difference_l2': diffnorm,
        'max_abs': delta.abs().max().item(),
        'finite': bool(
            torch.isfinite(actual).all() and torch.isfinite(reference).all()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('../output/h4-wide.json'))
    parser.add_argument('--linear-only', action='store_true')
    args = parser.parse_args()
    setup_torch({})
    torch.manual_seed(7)
    model = nn.TabPack(
        n_numerical_features=612,
        categorical_cardinalities=[477],
        d_out=1,
        n_blocks=[1, 2, 2, 3],
        d_block=[64, 128, 256, 512],
        dropout=0.0,
        pack_size=4,
        numerical_embeddings={
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': [4, 8, 16, 32],
            'init_scale': [3.1845] * 4,
        },
        forward_impl='indexed',
    ).cuda()
    with torch.no_grad():
        model.num_module.elementwise_affine_weight.uniform_(-0.2, 0.2)
        model.num_module.elementwise_affine_bias.uniform_(-0.2, 0.2)
    if args.linear_only:
        model.backbone.n_blocks.fill_(1)
        model.backbone.blocks[0].activation = torch.nn.Identity()
        model.output.forward = lambda x, pack_idx=None: x
    models = [model, copy.deepcopy(model)]
    numeric = torch.randn(4, 256, 612, device='cuda')
    numeric.requires_grad_(args.linear_only)
    categorical = torch.randint(0, 477, (4, 256, 1), device='cuda')
    target = torch.randn(4, 256, 1, device='cuda')
    upstream = torch.randn(4, 256, 512, device='cuda') if args.linear_only else None
    outputs = []
    gradients = []
    first_outputs = []
    for enabled, model in zip((False, True), models):
        set_variant(enabled)
        numeric.grad = None
        hook = model.backbone.blocks[0].linear.register_forward_hook(
            lambda _m, _args, value: first_outputs.append(value.detach().clone())
        )
        with torch.autocast('cuda', torch.bfloat16):
            value = model(numeric, categorical)
        loss = (
            (value.float() * upstream).mean()
            if args.linear_only
            else (value.float() - target).square().mean()
        )
        loss.backward()
        hook.remove()
        outputs.append(value.detach().clone())
        gradients.append(
            {
                name: p.grad.clone()
                for name, p in model.named_parameters()
                if p.grad is not None
            }
        )
        if numeric.grad is not None:
            gradients[-1]['raw_numerical_input'] = numeric.grad.clone()
    report = {
        'linear_only_fixed_upstream': args.linear_only,
        'shape': [4, 256, 20061],
        'widths': [64, 128, 256, 512],
        'embedding_dims': [4, 8, 16, 32],
        'init_scale': 3.1845,
        'prediction': error(outputs[1], outputs[0]),
        'first_linear_output': error(first_outputs[1], first_outputs[0]),
        'gradients': {
            name: error(gradients[1][name], reference)
            for name, reference in gradients[0].items()
        },
    }
    if not args.linear_only:
        with torch.no_grad():
            spec = h4._spec(models[1])
            widths = models[0].backbone.blocks[0].linear.out_features
            update = gradients[0]['backbone.blocks.0.linear.weight']
            baseline = GroupedNewtonSchulz()(update, widths, rectangular=True).clone()
            compact_runtime = h4.CompactNS(spec)
            compact_runtime.validate_padding(update, widths, rectangular=True)
            candidate = compact_runtime(update, widths, rectangular=True)
            report['ns_updates'] = [error(a, b) for a, b in zip(candidate, baseline)]
            report['ns_update_all'] = error(candidate, baseline)
    report['math_flags'] = {
        'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'allow_bf16_reduced_precision_reduction': (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
    }
    report['torch'] = torch.__version__
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    all_errors = [
        report['prediction'],
        report['first_linear_output'],
        *report['gradients'].values(),
        *report.get('ns_updates', []),
    ]
    assert all(item['finite'] for item in all_errors)
    assert report['prediction']['relative_l2'] < 0.01
    assert report['first_linear_output']['relative_l2'] < 0.01
    assert all(item['relative_l2'] < 0.05 for item in report['gradients'].values())
    assert all(item['relative_l2'] < 0.02 for item in report.get('ns_updates', []))


if __name__ == '__main__':
    main()
