"""Regression tests for the cache boundary around compiled indexed routing."""

import copy

import pytest
import torch

from common.sweep import WORKLOADS, comparison_jobs
from tabpackage import nn
from tabpackage._kernels.config import KernelConfig
from tabpackage._training import _compile_indexed_forward, _gather_batch


@pytest.fixture
def isolated_dynamo():
    # The CPU tracing backend and CUDA Inductor share the cache limit for
    # TabPack._forward_impl's code object. Keep every within-run guard intact.
    torch._dynamo.reset()
    try:
        yield
    finally:
        torch._dynamo.reset()


@pytest.mark.usefixtures('isolated_dynamo')
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_compiled_gather(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires GPU')
    with pytest.raises(TypeError):
        KernelConfig.parse({'compile_gather': 1})
    for layout in ('active_grouped_first', 'active_hidden', 'padded'):
        assert KernelConfig.parse(
            {'layout': layout, 'compile_gather': True}
        ).compile_gather
    data = {
        'x_num': torch.randn(19, 984, device=device),
        'x_cat': torch.randint(0, 3, (19, 2), device=device),
        'y': torch.arange(19, device=device),
    }
    compiled = torch.compile(
        _gather_batch,
        fullgraph=True,
        backend='inductor' if device == 'cuda' else 'eager',
    )
    for n in (5, 2):
        for idx in torch.rand(n, 19, device=device).argsort(1).split(8, dim=1):
            batch = compiled(data, idx, torch.device(device))
            for name, value in data.items():
                torch.testing.assert_close(batch[name], value[idx], atol=0, rtol=0)


def test_comparison_cases():
    jobs = list(comparison_jobs(WORKLOADS))
    assert len({(w, name) for w, name, _, _ in jobs}) == len(jobs) == 160
    for _, name, family, cfg in jobs:
        assert cfg['compile_model']
        if name.endswith('tuned'):
            assert cfg['kernels']['backbone_autotune']
            assert cfg['kernels'].get('direct_input', False) == (
                family == 'active_grouped_first' and not cfg.get('embedding_dims')
            )


@pytest.mark.usefixtures('isolated_dynamo')
def test_dynamic_pack_reuses_graphs_after_removal():
    torch.manual_seed(7)
    model = nn.TabPack(
        n_numerical_features=2,
        categorical_cardinalities=[],
        d_out=1,
        n_blocks=[2, 3, 4, 1] * 5,
        d_block=[32, 64, 16, 128] * 5,
        dropout=0.0,
        pack_size=20,
        forward_impl='indexed',
        numerical_embeddings={
            'type': nn.CosineEmbeddingsPack,
            'd_embedding': [2, 4, 4, 2] * 5,
            'init_scale': 1.0,
        },
    )
    graphs = []

    def trace(gm, inputs):
        graphs.append(gm)
        return gm.forward

    compiled = _compile_indexed_forward(
        model, backend=trace, fullgraph=True, dynamic=True
    )
    for i in range(12):
        for train in (True, False):
            model.train(train)
            x = torch.randn(20 - i, 17, 2) if train else torch.randn(17, 2)
            with torch.set_grad_enabled(train):
                torch.testing.assert_close(compiled(x, None), model(x, None))
        model.remove(pack_idx=torch.tensor([0]))
    assert 2 <= len(graphs) < 8


def test_compilation_window_stops_before_validation(tmp_path, monkeypatch):
    from common.profiling import Instrumenter, Schedule

    inst = Instrumenter('timing', tmp_path, Schedule(0, 1))
    inst.track_compilation = True
    inst.active = True
    counts = [0, 0]
    monkeypatch.setattr(inst, '_compile_counts', lambda: tuple(counts))
    monkeypatch.setattr(inst, '_end', lambda: None)
    inst._track_graphs('gather')
    inst._track_graphs('forward')
    counts[:] = [1, 0]
    inst._track_graphs('loss')
    inst.step_end()
    counts[:] = [5, 4]
    model = nn.TabPack(
        n_numerical_features=2,
        categorical_cardinalities=[],
        d_out=1,
        n_blocks=1,
        d_block=8,
        dropout=0.0,
        pack_size=2,
    )
    inst.record_kernels(KernelConfig(), model, None, None)
    assert inst.kernel_dispatch['compilation'] == {
        'forward_graphs': 1,
        'timed_graphs': 1,
        'graph_breaks': 0,
    }


@pytest.mark.usefixtures('isolated_dynamo')
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_compiled_indexed_routes_follow_depth_changes(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires GPU')
    torch.manual_seed(7)
    model = nn.TabPack(
        n_numerical_features=8,
        categorical_cardinalities=[],
        d_out=1,
        n_blocks=[3, 1, 2, 1],
        d_block=[16, 8, 12, 16],
        dropout=0.0,
        pack_size=4,
        forward_impl='indexed',
    ).to(device)
    ref = copy.deepcopy(model)
    saved = copy.deepcopy(model.state_dict())
    model.forward = _compile_indexed_forward(
        model, backend='eager' if device == 'cpu' else 'inductor', fullgraph=True
    )

    def check(idx=None):
        x = torch.randn(
            model.pack_size if idx is None else len(idx), 11, 8, device=device
        )
        expected = ref(x, None, idx)
        actual = model(x, None, idx)
        torch.testing.assert_close(actual, expected)
        for block, out in [(model, actual), (ref, expected)]:
            block.zero_grad()
            out.sum().backward()
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)

    check()
    check()
    for block in (model, ref):
        block.backbone.n_blocks.copy_(torch.tensor([1, 3, 1, 2], device=device))
    check()
    check(torch.tensor([3, 1], device=device))
    for block in (model, ref):
        block.load_state_dict(saved)
    check()
    for block in (model, ref):
        block.remove(pack_idx=torch.tensor([0], device=device))
    check()


def test_backend_selection_respects_dispatch_and_data(tmp_path):
    import json

    from common.sweep_status import read_rows, select_config

    (tmp_path / 'gpu.txt').write_text('GPU-test')
    (tmp_path / 'comparison').touch()
    name = 'maps_routing'

    def add(case, ms, *, fallbacks=0, hash_value='same'):
        for w, label, family, config in comparison_jobs([name]):
            if label == case:
                break
        assert label == case
        folder = tmp_path / w / label
        folder.mkdir(parents=True, exist_ok=True)
        dispatch = {
            'active_calls': 20,
            'autotune': [{'layer': 0}],
            'fallbacks': fallbacks,
            'compilation': {'forward_graphs': 1, 'timed_graphs': 0},
        }
        report = {
            'config': config,
            'environment': {'gpu_uuid': 'test'},
            'sampled_hyperparameters': [1],
            'data_hashes': {'train': hash_value},
            'training_loop_steps': 20,
            'train_profile': {'kernel_dispatch': dispatch, 'window_complete': True},
        }
        result = {
            'workload': w,
            'case': case,
            'gpu': 'GPU-test',
            'config': config,
            'status': 'ok',
            'step_ms': ms,
            'dispatch': dispatch,
        }
        (folder / 'status.json').write_text(json.dumps(result))
        (folder / 'report.json').write_text(json.dumps(report))

    def select():
        total, rows = read_rows(tmp_path, name)
        assert total == 20
        return select_config(tmp_path, name, rows)[1]

    add('padded-native', 10)
    add('active_grouped_first-tuned', 8)
    assert select() == 'active_grouped_first-tuned'
    add('active_grouped_first-tuned', 11)
    assert select() == 'padded-native'
    add('active_grouped_first-tuned', 8, fallbacks=1)
    assert select() == 'padded-native'
    add('padded-triton_replay', 5)
    assert select() == 'padded-native'
    add('active_grouped_first-tuned', 8, hash_value='other')
    with pytest.raises(ValueError, match='Inconsistent data'):
        select()


@pytest.mark.usefixtures('isolated_dynamo')
@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU')
def test_native_training_isolated_from_active_backend():
    import tabpackage
    from common import data, run

    configs = {name: cfg for _, name, _, cfg in comparison_jobs(['synthetic_small'])}
    native = configs['padded-native']
    arrays, meta = data.load(native)
    datasets = {
        s: {k: torch.as_tensor(v[:512], device='cuda') for k, v in arrays[s].items()}
        for s in ('train', 'val')
    }

    def fit(cfg):
        cfg = dict(cfg, n_models=4, depth_min=2, dropout_max=0.0, batch_size=256)
        kwargs = run.build_train_kwargs(cfg, meta, datasets, 1)
        assert kwargs['compile_model']
        trained = tabpackage.train(**kwargs)
        return trained.load_model_state_dicts(torch.arange(cfg['n_models']))

    original = nn.LinearPack
    first = fit(native)
    active = fit(configs['active_grouped_first-tuned'])
    assert first.keys() == active.keys()
    assert nn.LinearPack is original
    torch.testing.assert_close(first, fit(native), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU')
@pytest.mark.parametrize('rectangular', [False, True])
def test_optimizer_resume_after_removal(rectangular):
    from tabpackage._kernels.active.grouped_fixed_optimizer import GroupedFixedMuonAdamW
    from tabpackage._kernels.active.grouped_mlp_block import GroupedMLPBlock

    torch.manual_seed(19)
    widths = [32, 64, 96]
    inputs = [67] * 3 if rectangular else widths

    def make():
        block = GroupedMLPBlock(
            inputs, widths, device='cuda', autotune=True, epilogue='relu'
        )
        opt = GroupedFixedMuonAdamW(
            block.weight,
            block.bias,
            block.shapes,
            muon_lr=0.02,
            adamw_lr=0.001,
            weight_decay=0.03,
            newton_schulz_algorithm='gram' if rectangular else 'standard',
            gram_split_k=2 if rectangular else 1,
        )
        return block, opt

    def step(pair, ids, x):
        block, opt = pair
        opt.zero_grad()
        y = block(x, ids)
        y.float().sum().backward()
        dw = block.weight.grad.split([a * b for a, b in block.shapes])
        db = block.bias.grad.split(widths)
        for i in range(len(widths)):
            if i not in ids:
                assert not dw[i].count_nonzero() and not db[i].count_nonzero()
        opt.step(ids)

    def sample(ids):
        return torch.randn(
            65, sum(inputs[i] for i in ids), device='cuda', dtype=torch.bfloat16
        )

    live = make()
    for ids in ((0, 1, 2), (2, 0)):
        step(live, ids, sample(ids))
    restored = make()
    restored[0].load_state_dict(live[0].state_dict())
    restored[1].load_state_dict(live[1].state_dict())
    for ids in ((2, 0), (0, 1, 2)):
        x = sample(ids)
        for pair in (live, restored):
            step(pair, ids, x)
        for original, resumed in zip(live, restored, strict=True):
            torch.testing.assert_close(
                original.state_dict(), resumed.state_dict(), rtol=0, atol=0
            )
