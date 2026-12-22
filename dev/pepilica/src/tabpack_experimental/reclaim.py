"""Rebuild one layer at a time after permanent candidate removal."""

import torch
from torch import nn


@torch.no_grad()
def shrink_layer(block, optimizer, keep):
    """Preserve all surviving state and rebuild only shape-dependent workspaces."""
    if block.weight.grad is not None or block.bias.grad is not None:
        raise RuntimeError('Clear gradients before reclaiming slots')
    if keep != tuple(sorted(set(keep))) or not set(keep).issubset(block.slot_ids):
        raise ValueError('Expected surviving slots in original order')
    if not keep:
        block.replace_slots(
            (),
            nn.Parameter(block.weight.new_empty(0)),
            nn.Parameter(block.bias.new_empty(0)),
        )
        return None

    slots = [block.slot_index[i] for i in keep]
    weights = [h * d for h, d in block.parameter_shapes]
    biases = [h for h, _ in block.parameter_shapes]

    def select(tensor, sizes, *, out=None):
        chunks = tensor.split(sizes)
        return torch.cat([chunks[j] for j in slots], out=out)

    w = nn.Parameter(select(block.weight, weights))
    b = nn.Parameter(select(block.bias, biases))
    # Keep the rectangular algorithm even if all remaining matrices are square.
    engine = getattr(optimizer, '_rectangular', optimizer)
    options = {}
    if hasattr(engine, 'gram_split_k'):
        options = {
            'gram_split_k': engine.gram_split_k,
            'newton_schulz_algorithm': 'gram'
            if engine._gram_iteration is not None
            else 'standard',
        }
    new = type(engine)(
        w,
        b,
        tuple(block.shapes[i] for i in keep),
        tile=engine.tile,
        muon_newton_schulz_steps=engine.steps,
        muon_nesterov=engine.nesterov,
        # The current device-side hyperparameters are copied below.
        muon_lr=0.0,
        adamw_lr=0.0,
        weight_decay=0.0,
        **options,
    )
    new.hyper.copy_(engine.hyper[slots])
    new.bias_steps.copy_(engine.bias_steps[slots])
    select(engine.momentum, weights, out=new.momentum)
    select(engine.exp_avg, biases, out=new.exp_avg)
    select(engine.exp_avg_sq, biases, out=new.exp_avg_sq)
    block.replace_slots(keep, w, b)
    return new
