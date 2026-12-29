from contextlib import ExitStack

import pytest
import torch
from tabpack_experimental.grouped_fixed_optimizer import GroupedFixedMuonAdamW
from tabpack_experimental.grouped_mlp_block import GroupedMLPBlock
from tabpack_experimental.reclaim import shrink_layer

from dev.pepilica.scripts.active_integration import install_compact_checkpoints
from dev.pepilica.tests.helpers import _make_tabpack_pair, cuda
from tabpackage import optim


@cuda
@pytest.mark.parametrize(
    'rectangular,gram', [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize('epilogue', ['separate', 'relu_dropout'])
def test_reclaimed_slots_match_unpruned_updates(rectangular, gram, epilogue):
    widths = (32, 16, 64, 32)
    inputs = (7, 25, 13, 32) if rectangular else widths
    options = {
        'device': 'cuda',
        'dtype': torch.float32,
        'dropout': (0.1, 0, 0.4, 0.2),
        'epilogue': epilogue,
    }
    dense = GroupedMLPBlock(inputs, widths, **options)
    routed = GroupedMLPBlock(inputs, widths, **options)
    routed.load_state_dict(dense.state_dict())

    def optimizer(block):
        return GroupedFixedMuonAdamW(
            block.weight,
            block.bias,
            block.parameter_shapes,
            muon_lr=[0.001, 0.002, 0.01, 0.012],
            adamw_lr=[0.01, 0.002, 0.005, 0.003],
            weight_decay=[0.02, 0.01, 0.0, 0.001],
            newton_schulz_algorithm='gram' if gram else 'standard',
            gram_split_k=2 if gram else 1,
        )

    def equal(a, b):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def run(block, x, active, seed, dy):
        z = x.detach().requires_grad_()
        for _ in range(2):
            y = block(z, active, seed=seed)
            y.backward(dy)
        return y, z.grad

    ref_opt, opt = optimizer(dense), optimizer(routed)
    for idx, active in enumerate([(0, 1, 2, 3), (3, 0, 2), (2, 0), (0, 2, 3)]):
        members = tuple(routed.slot_index[i] for i in active)
        x = torch.randn(
            17, sum(inputs[i] for i in active), device='cuda', dtype=torch.bfloat16
        )
        seed = torch.tensor(93, device='cuda')
        dy = torch.randn(
            17, sum(widths[i] for i in active), device='cuda', dtype=x.dtype
        )

        equal(run(dense, x, active, seed, dy), run(routed, x, active, seed, dy))
        with pytest.raises(RuntimeError, match='Clear gradients'):
            shrink_layer(routed, opt, (0, 2))

        def select(tensor, weights):
            chunks = tensor.split(
                [h * d if weights else h for h, d in dense.parameter_shapes]
            )
            return torch.cat([chunks[i] for i in routed.slot_ids])

        equal(routed.weight.grad, select(dense.weight.grad, True))
        equal(routed.bias.grad, select(dense.bias.grad, False))
        ref_opt.step(active)
        opt.step(members)
        opt.zero_grad(set_to_none=False)
        assert not routed.weight.grad.any()
        opt.zero_grad()
        ref_opt.zero_grad()
        if idx == 1:
            opt = shrink_layer(routed, opt, (0, 2, 3))
        for name in ('weight', 'bias', 'momentum', 'exp_avg', 'exp_avg_sq'):
            equal(
                getattr(opt, name),
                select(getattr(ref_opt, name), name in ('weight', 'momentum')),
            )
        equal(opt.bias_steps, ref_opt.bias_steps[list(routed.slot_ids)])
        equal(opt.hyper, ref_opt.hyper[list(routed.slot_ids)])


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
@pytest.mark.parametrize('embeddings', [False, True])
def test_pruned_metadata_and_empty_layers(grouped_first, embeddings):
    model, opt, backend, native, _ = _make_tabpack_pair(
        grouped_first,
        embeddings,
        host_init=True,
        reclaim_threshold=0.25,
    )
    model.eval()
    native.eval()
    with ExitStack() as patches, torch.no_grad():
        install_compact_checkpoints(patches, backend)
        num = torch.randn(17, 3, device='cuda')
        cat = torch.randint(3, (17, 1), device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            expected = model(num, cat)
        for local in (0, 1):
            removed = torch.tensor([local], device='cuda')
            mapping = model.remove(pack_idx=removed)
            optim.optimizer_pack_remove(
                opt, pack_idx=removed, old_to_new_parameters=mapping
            )
            native.remove(pack_idx=removed)
            backend.ids.pop(local)
            backend.reclaim_inactive()
            assert model.pack_size == len(backend.ids)
            for b in model.backbone.blocks[int(not grouped_first) :]:
                assert b.linear.weight.is_meta and b.linear.bias.is_meta
                assert b.linear.pack_size == model.pack_size
                assert not list(b.linear.parameters())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                torch.testing.assert_close(
                    model(num, cat), expected[backend.ids], atol=0, rtol=0
                )
        assert backend.reclaims >= 2
        assert len(backend.grouped_optimizers) == int(grouped_first)
        assert all(block.weight.numel() == 0 for block in backend.mlp.blocks)
        backend.remove()
        native.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(model(num.cpu(), cat.cpu()), native(num, cat).cpu())
