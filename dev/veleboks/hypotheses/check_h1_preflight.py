"""Compare opt-in cached preflight with the unchanged grouped optimizer path."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from tabpackage import nn, optim
from tabpackage._muon_grouped import GroupedNewtonSchulz


class CPURuntime(GroupedNewtonSchulz):
    def __call__(self, update, widths, steps=5, active_pack_idx=None, **kwargs):
        if active_pack_idx is None:
            return optim._zeropower_via_newtonschulz5(update, steps)
        result = torch.zeros_like(update, dtype=torch.bfloat16)
        result[active_pack_idx] = optim._zeropower_via_newtonschulz5(
            update[active_pack_idx], steps
        )
        return result


def make_optimizer(device, inplace, nesterov, reuse, skip):
    layers = [
        nn.LinearPack(9, [4, 8], bias=False, pack_size=2).to(device) for _ in range(3)
    ]
    groups = [{'params': [layers[0].weight], 'muon': False}]
    groups += [
        optim.MuonAdamWPack.make_muon_parameter_group(layer, grouped_rectangular=True)
        for layer in layers[1:]
    ]
    optimizer = optim.MuonAdamWPack(
        groups,
        adamw_lr=0.001,
        muon_lr=0.01,
        weight_decay=0.1,
        pack_size=2,
        allow_inplace_grad_mutation=inplace,
        muon_nesterov=nesterov,
        muon_skip_zero_updates=skip,
        muon_backend='grouped',
    )
    optimizer._reuse_grouped_preflight = reuse
    if device == 'cpu':
        for layer in layers[1:]:
            optimizer._grouped_runtimes[id(layer.weight)] = CPURuntime()
    return layers, optimizer


def assert_tensors_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tensors_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tensors_equal(a, b)
    else:
        assert left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument(
        '--out', type=Path, default=Path('../output/h1-correctness.json')
    )
    args = parser.parse_args()
    torch.manual_seed(7)
    cases = 0
    for inplace, nesterov, skip in itertools.product((False, True), repeat=3):
        pairs = [
            make_optimizer(args.device, inplace, nesterov, reuse, skip)
            for reuse in (False, True)
        ]
        for original, candidate in zip(pairs[0][0], pairs[1][0]):
            candidate.load_state_dict(original.state_dict())
        for step in range(4):
            for i, original in enumerate(pairs[0][0]):
                grad = torch.randn_like(original.weight)
                if i:
                    grad[0, 4:] = 0
                    if skip and step % 2:
                        grad[1] = 0
                for layers, _optimizer in pairs:
                    layers[i].weight.grad = grad.clone()
            buffer_ids = [
                {
                    p: id(state['muon_momentum_buffer'])
                    for p, state in optimizer.state.items()
                    if 'muon_momentum_buffer' in state
                }
                for _layers, optimizer in pairs
            ]
            for _layers, optimizer in pairs:
                optimizer.step()
            for a, b in zip(pairs[0][0], pairs[1][0]):
                assert_tensors_equal(a.weight, b.weight)
                assert_tensors_equal(a.weight.grad, b.weight.grad)
            assert_tensors_equal(pairs[0][1].state_dict(), pairs[1][1].state_dict())
            for (_layers, optimizer), old in zip(pairs, buffer_ids):
                for p, identity in old.items():
                    assert id(optimizer.state[p]['muon_momentum_buffer']) == identity
            cases += 1
    # The current validator checks the final candidate, not its individual inputs:
    # exact cancellation in padded entries is valid, NaN and infinity are invalid.
    validation_cases = 0
    for rectangular, bad in itertools.product((False, True), ('cancel', 'nan', 'inf')):
        widths = torch.tensor([4, 8], device=args.device)
        grad = torch.zeros(2, 8, 8, device=args.device)
        previous = torch.zeros_like(grad)
        grad[0, -1, 0] = 1.0
        previous[0, -1, 0] = -1.0 if bad == 'cancel' else float(bad)
        candidate = previous.lerp(grad, 0.5)
        runtime = GroupedNewtonSchulz()
        try:
            runtime.validate_padding(candidate, widths, rectangular=rectangular)
        except ValueError:
            assert bad != 'cancel'
        else:
            assert bad == 'cancel'
        validation_cases += 1
    report = {
        'device': args.device,
        'matched_optimizer_steps': cases,
        'padding_special_value_cases': validation_cases,
        'weight_max_abs_error': 0.0,
        'momentum_max_abs_error': 0.0,
        'gradient_max_abs_error': 0.0,
        'state_pointer_stability': True,
        'torch': torch.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
