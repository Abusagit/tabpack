import copy

import pytest
import torch
from tabpack_experimental.tabpack_adapter import (
    ActiveTabPackBackend,
    move_training_pack,
)
from torch.nn import functional as F

from tabpackage import nn as pack_nn
from tabpackage import optim
from tabpackage._training import make_optimizer_pack


def reference(block, x, active, selected):
    weight = block.weight.detach().clone().requires_grad_()
    bias = block.bias.detach().clone().requires_grad_()
    wo, bo = {}, {}
    weight_end = bias_end = 0
    for i in block.slot_ids:
        h, d = block.shapes[i]
        wo[i], bo[i] = weight_end, bias_end
        weight_end += h * d
        bias_end += h
    pieces = []
    pos = 0
    for i in active:
        h, d = block.shapes[i]
        value = x[:, pos : pos + d]
        pos += d
        if i in selected:
            value = F.linear(
                value.float(),
                weight[wo[i] : wo[i] + h * d].view(h, d).to(x.dtype).float(),
                bias[bo[i] : bo[i] + h].float(),
            ).to(x.dtype)
            if block.activation == 'relu':
                value = F.relu(value)
        pieces.append(value)
    return torch.cat(pieces, dim=1), weight, bias


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def _optimizer_snapshot(opt):
    return opt.weight.detach().clone(), opt.bias.detach().clone(), opt.state_dict()


def _make_tabpack_pair(
    grouped_first, embeddings, *, host_init=False, **backend_options
):
    widths = (32, 64, 16)
    depths = (3, 1, 2)
    options = {
        'n_numerical_features': 3,
        'categorical_cardinalities': [3],
        'd_out': 1,
        'n_blocks': list(depths),
        'd_block': list(widths),
        'dropout': [0.0] * 3,
        'pack_size': 3,
    }
    if embeddings:
        options['numerical_embeddings'] = {
            'type': pack_nn.CosineEmbeddingsPack,
            'd_embedding': [4, 8, 6],
            'max_d_embedding': 8,
            'init_scale': [0.1] * 3,
        }
    model = pack_nn.TabPack(**options)
    control = copy.deepcopy(model).cuda()
    if host_init:
        move_training_pack(
            model, 'cuda', grouped_first=grouped_first, move=pack_nn.TabPack.to
        )
        for index, block in enumerate(model.backbone.blocks):
            assert block.linear.weight.is_cuda == (index == 0 and not grouped_first)
    else:
        model.cuda()
    opt = make_optimizer_pack(
        model,
        type=optim.MuonAdamWPack,
        muon_lr=[0.01] * 3,
        adamw_lr=[0.001] * 3,
        weight_decay=[0.02] * 3,
    )
    control_opt = make_optimizer_pack(
        control,
        type=optim.MuonAdamWPack,
        muon_lr=[0.01] * 3,
        adamw_lr=[0.001] * 3,
        weight_decay=[0.02] * 3,
    )
    hps = [
        {
            'model': {'d_block': w, 'n_blocks': d, 'dropout': 0.0},
            'optimizer': {'muon_lr': 0.01, 'adamw_lr': 0.001, 'weight_decay': 0.02},
        }
        for w, d in zip(widths, depths)
    ]
    ids = [0, 1, 2]
    backend = ActiveTabPackBackend(
        model, opt, ids, hps, grouped_first=grouped_first, **backend_options
    )
    return model, opt, backend, control, control_opt
