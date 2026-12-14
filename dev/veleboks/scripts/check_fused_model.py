"""Check explicit model variant, gradients, selected pack and native restoration."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument(
        '--out', type=Path, default=Path('../output/model-correctness.json')
    )
    args = parser.parse_args()
    import torch

    from common import run
    from dev.veleboks.hypotheses import fused_model
    from tabpackage import nn

    if not args.cpu:
        run.setup_torch({})
    device = 'cpu' if args.cpu else 'cuda'
    records = []
    for dimension, cats in ((32, []), (32, [3, 5]), (64, [])):
        print(f'Checking E={dimension}, categorical={cats}', flush=True)
        run.VARIANTS['native']({})
        torch.manual_seed(72)
        model = (
            nn.TabPack(
                n_numerical_features=11,
                categorical_cardinalities=cats,
                d_out=1,
                n_blocks=[1, 2],
                d_block=[32, 64],
                dropout=0.0,
                pack_size=2,
                numerical_embeddings={
                    'type': nn.CosineEmbeddingsPack,
                    'd_embedding': [4, dimension],
                    'init_scale': [0.2, 1.0],
                },
                forward_impl='indexed',
            )
            .to(device)
            .train()
        )
        with torch.no_grad():
            model.num_module.elementwise_affine_weight.normal_(std=0.2)
            model.num_module.elementwise_affine_bias.normal_(std=0.1)
        native_forward = nn.TabPack.forward
        candidate = copy.deepcopy(model)
        x = torch.randn(19, 11, device=device)
        xc = (
            torch.stack([torch.randint(c, (19,), device=device) for c in cats], -1)
            if cats
            else None
        )

        def forward(module, index=None, x=x, xc=xc):
            with torch.autocast(device, torch.bfloat16, enabled=not args.cpu):
                return module(x, xc, index)

        expected = forward(model)
        expected.float().square().mean().backward()
        run.VARIANTS['fused-embeddings']({})
        actual = forward(candidate)
        actual.float().square().mean().backward()

        def relative(a, b):
            return float(
                (a.detach().float() - b.detach().float()).norm()
                / b.detach().float().norm().clamp_min(1e-10)
            )

        output_error = relative(actual, expected)
        grad_error = max(
            relative(p.grad, dict(model.named_parameters())[n].grad)
            for n, p in candidate.named_parameters()
            if p.grad is not None
        )
        assert output_error < 0.01 and grad_error < 0.05, (output_error, grad_error)
        candidate.eval()
        indices = torch.tensor([1, 0], device=device)
        with torch.no_grad():
            selected = forward(candidate, indices)
        dispatch = fused_model.stats()
        run.VARIANTS['native']({})
        assert nn.TabPack.forward is native_forward
        with torch.no_grad():
            reference_selected = forward(candidate, indices)
        selected_error = relative(selected, reference_selected)
        assert selected_error < 0.01
        assert (
            (dispatch['fused_forward_calls'] == 0)
            if args.cpu
            else (dispatch['fused_forward_calls'] >= 2)
        )
        records.append(
            {
                'dimension': dimension,
                'categorical': cats,
                'output_relative_l2': output_error,
                'gradient_max_relative_l2': grad_error,
                'selected_relative_l2': selected_error,
                'dispatch': dispatch,
            }
        )
    result = {'device': device, 'passed': True, 'records': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
