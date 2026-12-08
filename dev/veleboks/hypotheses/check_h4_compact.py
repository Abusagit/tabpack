"""Numerical and lifecycle checks for compact numerical channels and first-layer NS."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from common.run import setup_torch
from dev.veleboks.hypotheses import h4_compact as h4
from tabpackage import nn, optim
from tabpackage._training import make_optimizer_pack


def relative_l2(actual, expected):
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-12)
    ).item()


def make_model(device):
    model = nn.TabPack(
        n_numerical_features=12,
        categorical_cardinalities=[3, 5],
        d_out=1,
        n_blocks=[1, 2, 2, 3],
        d_block=[8, 16, 24, 32],
        dropout=0.0,
        pack_size=4,
        numerical_embeddings={
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': [4, 8, 16, 32],
            'init_scale': [0.01, 0.1, 1.0, 3.0],
        },
        forward_impl='indexed',
    ).to(device)
    with torch.no_grad():
        for p in (
            model.num_module.elementwise_affine_weight,
            model.num_module.elementwise_affine_bias,
        ):
            p.uniform_(-0.2, 0.2)
    return model


def set_variant(enabled):
    nn.TabPack.forward = h4._tab_forward if enabled else h4._ORIGINAL_TAB_FORWARD
    nn.LinearPack.forward = (
        h4._linear_forward if enabled else h4._ORIGINAL_LINEAR_FORWARD
    )
    optim.MuonAdamWPack._step_muon = (
        h4._step_muon if enabled else h4._ORIGINAL_STEP_MUON
    )
    optim.MuonAdamWPack._validate_grouped_updates = (
        h4._validate_grouped_updates if enabled else h4._ORIGINAL_VALIDATE
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out', type=Path, default=Path('../output/h4-correctness.json')
    )
    args = parser.parse_args()
    setup_torch({})
    device = 'cuda'
    torch.manual_seed(7)
    models = [make_model(device)]
    models.append(copy.deepcopy(models[0]))
    optimizers = [
        make_optimizer_pack(
            m,
            type=optim.MuonAdamWPack,
            adamw_lr=0.001,
            muon_lr=0.01,
            weight_decay=0.01,
            muon_backend='grouped',
            support_replacement=True,
        )
        for m in models
    ]
    xn = torch.randn(4, 17, 12, device=device)
    xc = torch.stack(
        [
            torch.randint(0, 3, (4, 17), device=device),
            torch.randint(0, 5, (4, 17), device=device),
        ],
        dim=-1,
    )
    target = torch.randn(4, 17, 1, device=device)
    metrics = {
        'prediction_relative_l2': [],
        'gradient_relative_l2': [],
        'parameter_relative_l2_after_step': [],
    }
    for step in range(3):
        outputs = []
        gradients = []
        for enabled, model, optimizer in zip((False, True), models, optimizers):
            set_variant(enabled)
            optimizer.zero_grad()
            with torch.autocast('cuda', torch.bfloat16):
                output = model(xn, xc)
            (output.float() - target).square().mean().backward()
            outputs.append(output.detach().clone())
            gradients.append(
                {
                    name: p.grad.clone()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                }
            )
            optimizer.step()
        metrics['prediction_relative_l2'].append(relative_l2(outputs[1], outputs[0]))
        metrics['gradient_relative_l2'].append(
            max(
                relative_l2(gradients[1][name], value)
                for name, value in gradients[0].items()
            )
        )
        metrics['parameter_relative_l2_after_step'].append(
            max(
                relative_l2(a, b)
                for a, b in zip(models[1].parameters(), models[0].parameters())
            )
        )
    # Exercise the supported training lifecycle, not model-only inference.
    metrics['lifecycle_training_prediction_relative_l2'] = []
    metrics['lifecycle_training_gradient_relative_l2'] = []
    metrics['same_state_lifecycle_prediction_relative_l2'] = []
    metrics['same_state_lifecycle_gradient_relative_l2'] = []
    metrics['same_state_lifecycle_update_relative_l2'] = []
    for remove in (False, True):
        if not remove:
            models[1].load_state_dict(models[0].state_dict())
            optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
            for enabled, model, optimizer in zip((False, True), models, optimizers):
                set_variant(enabled)
                idx = torch.tensor([1], device=device)
                model.replace(
                    pack_idx=idx,
                    numerical_embeddings={'d_embedding': [4]},
                    d_block=[16],
                    n_blocks=[2],
                )
                optimizer.replace(pack_idx=idx, module=model)
            models[1].load_state_dict(models[0].state_dict())
        else:
            for model, optimizer in zip(models, optimizers):
                idx = torch.tensor([0, 2, 3], device=device)
                mapping = model.remove(pack_idx=idx)
                optim.optimizer_pack_remove(
                    optimizer, pack_idx=idx, old_to_new_parameters=mapping
                )
        for _ in range(2):
            values = []
            gradients = []
            for enabled, model, optimizer in zip((False, True), models, optimizers):
                set_variant(enabled)
                optimizer.zero_grad()
                n = model.pack_size
                with torch.autocast('cuda', torch.bfloat16):
                    value = model(xn[:n], xc[:n])
                (value.float() - target[:n]).square().mean().backward()
                values.append(value.detach().clone())
                gradients.append(
                    {
                        name: p.grad.clone()
                        for name, p in model.named_parameters()
                        if p.grad is not None
                    }
                )
                optimizer.step()
            metrics['lifecycle_training_prediction_relative_l2'].append(
                relative_l2(values[1], values[0])
            )
            metrics['lifecycle_training_gradient_relative_l2'].append(
                max(
                    relative_l2(gradients[1][name], value)
                    for name, value in gradients[0].items()
                )
            )
        # Separate operator correctness from BF16 trajectory/ReLU amplification.
        # Synchronize *both* states immediately before this comparison.
        models[1].load_state_dict(models[0].state_dict())
        optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
        aligned_outputs = []
        aligned_gradients = []
        aligned_updates = []
        for enabled, model, optimizer in zip((False, True), models, optimizers):
            set_variant(enabled)
            optimizer.zero_grad()
            n = model.pack_size
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            with torch.autocast('cuda', torch.bfloat16):
                value = model(xn[:n], xc[:n])
            (value.float() - target[:n]).square().mean().backward()
            aligned_outputs.append(value.detach().clone())
            aligned_gradients.append(
                {
                    name: p.grad.clone()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                }
            )
            optimizer.step()
            aligned_updates.append(
                {
                    name: p.detach() - before[name]
                    for name, p in model.named_parameters()
                }
            )
        metrics['same_state_lifecycle_prediction_relative_l2'].append(
            relative_l2(aligned_outputs[1], aligned_outputs[0])
        )
        metrics['same_state_lifecycle_gradient_relative_l2'].append(
            max(
                relative_l2(aligned_gradients[1][name], value)
                for name, value in aligned_gradients[0].items()
            )
        )
        metrics['same_state_lifecycle_update_relative_l2'].append(
            max(
                relative_l2(aligned_updates[1][name], value)
                for name, value in aligned_updates[0].items()
            )
        )
    # Nonzero momentum in a subsequently omitted channel must fail *before* mutation.
    set_variant(True)
    model, optimizer = models[1], optimizers[1]
    optimizer.zero_grad()
    with torch.autocast('cuda', torch.bfloat16):
        value = model(xn[:1], xc[:1])
    value.float().square().mean().backward()
    first = model.backbone.blocks[0].linear.weight
    optimizer.state[first]['muon_momentum_buffer'][0, 0, 4] = 1.0
    before_state = copy.deepcopy(optimizer.state_dict())
    before_weights = [p.detach().clone() for p in model.parameters()]
    before_gradients = [
        None if p.grad is None else p.grad.clone() for p in model.parameters()
    ]
    try:
        optimizer.step()
    except ValueError as error:
        assert 'zero update padding' in str(error)
    else:
        raise AssertionError('nonzero omitted momentum was silently discarded')
    for p, weight, grad in zip(model.parameters(), before_weights, before_gradients):
        torch.testing.assert_close(p, weight, rtol=0, atol=0)
        if grad is not None:
            torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
    after_state = optimizer.state_dict()
    assert before_state['state'].keys() == after_state['state'].keys()
    for key, state in before_state['state'].items():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, after_state['state'][key][name], rtol=0, atol=0
                )
            else:
                assert value == after_state['state'][key][name]
    metrics['omitted_momentum_rejected_atomically'] = True
    metrics['unsynced_trajectory_gradient_within_5pct'] = (
        max(metrics['lifecycle_training_gradient_relative_l2']) < 0.05
    )
    metrics['math_flags'] = {
        'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'allow_bf16_reduced_precision_reduction': (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
    }
    metrics['torch'] = torch.__version__
    metrics['scope'] = (
        'three BF16 training steps plus replacement/removal; not convergence'
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)
    assert max(metrics['prediction_relative_l2']) < 0.05
    assert max(metrics['parameter_relative_l2_after_step']) < 0.05
    assert max(metrics['gradient_relative_l2']) < 0.05
    assert max(metrics['lifecycle_training_prediction_relative_l2']) < 0.05
    assert max(metrics['same_state_lifecycle_prediction_relative_l2']) < 0.05
    assert max(metrics['same_state_lifecycle_gradient_relative_l2']) < 0.05
    assert max(metrics['same_state_lifecycle_update_relative_l2']) < 0.05
    assert all(
        torch.isfinite(torch.tensor(values)).all().item()
        for values in metrics.values()
        if isinstance(values, list)
    )


if __name__ == '__main__':
    main()
