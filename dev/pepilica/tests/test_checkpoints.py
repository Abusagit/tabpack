from contextlib import ExitStack

import pytest
import torch

from dev.pepilica.scripts.active_integration import install_compact_checkpoints
from dev.pepilica.tests.helpers import _make_tabpack_pair, cuda
from tabpackage import optim
from tabpackage._training import ModelCheckpointKey


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
@pytest.mark.parametrize('embeddings', [False, True])
def test_host_checkpoints_and_routed_eval(grouped_first, embeddings):
    model, opt, backend, native, _ = _make_tabpack_pair(
        grouped_first, embeddings, host_init=True
    )
    model.eval()
    native.eval()
    assert model.output.weight.is_cuda
    if embeddings:
        assert all(p.is_cuda for p in model.num_module.parameters())
    grouped = model.backbone.blocks[int(not grouped_first) :]
    if not grouped_first:
        assert model.backbone.blocks[0].linear.weight.is_cuda
    optimized = {p for group in opt.param_groups for p in group['params']}
    for b in grouped:
        for p in b.linear.parameters():
            assert p.device.type == 'cpu' and not p.requires_grad
            assert p not in optimized
    assert all(p.is_cuda for p in optimized)
    for g in backend.grouped_optimizers:
        assert g.weight.is_cuda and g.bias.is_cuda
        g.weight.grad = torch.randn_like(g.weight)
        g.bias.grad = torch.ones_like(g.bias)
    opt.step()

    # Prune before saving so local rows differ from the fixed parameter slots.
    remove = torch.tensor([1], device='cuda')
    mapping = model.remove(pack_idx=remove)
    optim.optimizer_pack_remove(opt, pack_idx=remove, old_to_new_parameters=mapping)
    backend.ids[:] = [0, 2]
    native.remove(pack_idx=remove)
    num = torch.randn(17, 3, device='cuda')
    cat = torch.randint(3, (17, 1), device='cuda')
    idx = torch.tensor([1, 0], device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        actual = model(num, cat, idx)
        torch.testing.assert_close(actual, model(num, cat)[idx], rtol=0, atol=0)
    assert backend.syncs == 0 and backend.fallback_calls == 0
    state = model.state_dict()
    assert backend.syncs == 1 and not backend.dirty
    native.load_state_dict(state, strict=True)
    with torch.inference_mode():
        for selected in (None, idx, torch.tensor([1, 1], device='cuda')):
            torch.testing.assert_close(
                model(num, cat, selected),
                native(num, cat, selected),
                atol=1e-5,
                rtol=1e-5,
            )
        with torch.autocast('cuda', dtype=torch.bfloat16):
            torch.testing.assert_close(
                actual, native(num, cat, idx), atol=0.04, rtol=0.04
            )
    model.state_dict()
    assert backend.syncs == 1
    backend.remove()
    assert all(p.device.type == 'cpu' for p in model.parameters())
    torch.testing.assert_close(
        model(num.cpu(), cat.cpu()), native(num, cat).cpu(), atol=1e-5, rtol=1e-5
    )


@cuda
@pytest.mark.parametrize('grouped_first', [False, True])
@pytest.mark.parametrize('embeddings', [False, True])
def test_compact_checkpoints(grouped_first, embeddings):
    model, opt, backend, native, _ = _make_tabpack_pair(
        grouped_first, embeddings, host_init=True
    )
    model.eval()
    native.eval()
    num = torch.randn(17, 3, device='cuda')
    cat = torch.randint(3, (17, 1), device='cuda')
    first = [ModelCheckpointKey(id=i, step=1) for i in backend.ids]
    with ExitStack() as patches, torch.no_grad():
        store = install_compact_checkpoints(patches, backend)
        store.retain(backend, set(), first, first)
        assert store.nbytes == sum(
            layer.block.weight.nbytes + layer.block.bias.nbytes
            for layer in backend.layers
        )
        for row in store.rows.values():
            assert row.device.type == 'cpu'
            assert row.untyped_storage().nbytes() == row.nbytes
        state = model.state_dict()
        assert 'backbone.blocks.1.linear.weight' not in state
        assert ('backbone.blocks.0.linear.weight' in state) != grouped_first
        store.expand(state, first)
        native.load_state_dict(state, strict=True)
        expected = model(num, cat)
        torch.testing.assert_close(native(num, cat), expected)

        # An ensemble retains candidate 0 at step 1 after its best step changes.
        previous = store.rows[first[0]].clone()
        for layer in backend.layers:
            block = layer.block
            block.bias.grad = torch.ones_like(block.bias)
        opt.step()
        current = ModelCheckpointKey(id=0, step=2)
        best = [current, *first[1:]]
        store.retain(backend, {first[0]}, best, [current])
        torch.testing.assert_close(store.rows[first[0]], previous, atol=0, rtol=0)
        assert not torch.equal(previous, store.rows[current])
        selected = [first[0], current, first[0]]
        state = model.state_dict()
        store.expand(state, selected)
        name = 'backbone.blocks.1.linear.bias'
        torch.testing.assert_close(state[name][0], state[name][2], atol=0, rtol=0)
        assert not torch.equal(state[name][0], state[name][1])
        state[name].zero_()
        store.retain(backend, set(best), best, [])
        assert set(store.rows) == set(best)
        with pytest.raises(RuntimeError, match='earlier checkpoint'):
            store.retain(backend, {first[0]}, best, [])
        state = model.state_dict()
        store.expand(state, best)
        native.load_state_dict(state, strict=True)
        # Only candidate 0 improved. All other rows must reproduce step 1.
        expected[0] = model(num, cat)[0]
        torch.testing.assert_close(native(num, cat), expected)
        assert backend.syncs == 0
        backend.remove()
    native.load_state_dict(model.state_dict(), strict=True)


@cuda
@pytest.mark.parametrize('ids', [(0,), (1, 2), (0, 2), (0, 1, 2)])
def test_checkpoint_transfers_only_missing_slots(monkeypatch, ids):
    from tabpack_experimental.compact_checkpoints import CompactCheckpoints

    _, _, backend, _, _ = _make_tabpack_pair(True, True, host_init=True)
    store = CompactCheckpoints(backend)
    keys = [ModelCheckpointKey(id=i, step=1) for i in ids]
    sources = {
        param.untyped_storage().data_ptr()
        for layer in backend.layers
        for param in (layer.block.weight, layer.block.bias)
    }
    cpu = torch.Tensor.cpu
    copied = []

    def record_cpu(tensor, *args, **kwargs):
        if tensor.is_cuda:
            # D2H must read a view of the original parameter, never a GPU copy.
            assert tensor.untyped_storage().data_ptr() in sources
            copied.append(tensor.nbytes)
        return cpu(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu', record_cpu)
        store.retain(backend, set(), keys, keys)
        assert sum(copied) == store.nbytes
        if ids == (0, 1, 2):
            assert len(copied) == 2 * len(backend.layers)
        copied.clear()
        store.retain(backend, set(), keys, [])
        assert not copied

    for key in keys:
        chunks = []
        for layer in backend.layers:
            block = layer.block
            views = dict(backend._views(block, block.weight, block.bias))
            if key.id in views:
                weight, bias = views[key.id]
                chunks.extend((weight.flatten(), bias))
        row = store.rows[key]
        assert row.untyped_storage().nbytes() == row.nbytes
        torch.testing.assert_close(row, torch.cat(chunks).cpu(), rtol=0, atol=0)
    backend.remove()


@cuda
@pytest.mark.parametrize('cached_head_tiles', [False, True])
def test_runner_reloads_after_permanent_pruning(tmp_path, cached_head_tiles):
    """Stop member 0 early, then reload it twice after runner hooks are removed."""
    from types import SimpleNamespace

    import tabpackage
    import tabpackage._training as training
    from common import run
    from dev.pepilica.scripts.active_integration import runner_context

    cfg = {
        'seed': 42,
        'n_models': 2,
        'widths': [32, 64],
        'depth_min': 2,
        'depth_max': 2,
        'embedding_dims': [4],
        'init_scale': [0.01, 0.1],
        'dropout_max': 0.0,
        'muon_lr': [0.001, 0.002],
        'adamw_lr': [0.001, 0.002],
        'weight_decay': [0.001, 0.002],
        'batch_size': 16,
        'inference_batch_size': 32,
        'max_ensemble_size': 2,
        'model_patience': 0,
        'ensemble_patience': 4,
        'autocast_dtype': 'bfloat16',
    }
    data = {
        k: {
            'x_num': torch.randn(32, 3, device='cuda'),
            'y': torch.randn(32, device='cuda'),
        }
        for k in ('train', 'val')
    }
    meta = {'task': 'regression', 'target_std': 1.0, 'cat_cardinalities': []}
    kwargs = run.build_train_kwargs(cfg, meta, data, max_epochs=3)
    scores = iter(([1.0, 3.0], [2.0, 2.0], [1.0]))

    def metric(*, y_true, y_pred):
        return y_pred.new_tensor(next(scores))

    kwargs['eval_metrics']['val']['rmse'] = metric
    opts = SimpleNamespace(
        compact_embeddings=True,
        direct_input=None,
        grouped_head=True,
        cached_head_tiles=cached_head_tiles,
        reclaim_threshold=0.01,
        padded_checkpoints=False,
        rectangular_epilogue='relu_dropout',
        square_epilogue='relu_dropout',
    )
    factory, rebuild = training.make_optimizer_pack, training.rebuild_checkpoint_store
    variants = run.VARIANTS.copy()
    with runner_context(
        SimpleNamespace(out=tmp_path, measure_epochs=None), opts, {}
    ) as (tracker, backends, _):
        trained = tabpackage.train(**run.VARIANTS['active_grouped_first'](kwargs))
        assert tracker.ids == [1]
        assert backends[0].reclaims > 0
    assert training.make_optimizer_pack is factory
    assert training.rebuild_checkpoint_store is rebuild
    assert run.VARIANTS == variants

    ids = torch.tensor([0, 1, 0])
    state = trained.load_model_state_dicts(ids)
    assert 'backbone.blocks.0.linear.weight' in state
    torch.save(state, tmp_path / 'export.pt')
    model = trained._make_model_pack(
        model_ids=ids, model_steps=trained.load_model_steps(ids)
    )
    model.load_state_dict(
        torch.load(tmp_path / 'export.pt', weights_only=True), strict=True
    )
    with torch.inference_mode():
        pred = model.eval()(data['val']['x_num'].cpu(), None)
        torch.testing.assert_close(pred[0], pred[2], rtol=0, atol=0)
        predictor = trained.make_predictor(
            ensemble_names=['greedy'], autocast_dtype=torch.bfloat16
        ).cuda()
        assert torch.isfinite(predictor(data['val']['x_num'], None)[1]['greedy']).all()
