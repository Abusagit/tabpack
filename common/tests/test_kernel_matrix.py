import json
from types import SimpleNamespace

import pytest
import torch

from common import run, sweep
from common.kernel_matrix import WORKLOADS
from tabpackage._kernels.config import KernelConfig


def test_torch_gram_compiles_with_symbolic_shapes():
    from tabpackage._kernels.padded.torch_gram_muon import torch_gram_newton_schulz

    compiled = torch.compile(
        torch_gram_newton_schulz, backend='eager', fullgraph=True, dynamic=True
    )
    for rows, cols in [(8, 64), (64, 8), (16, 16)]:
        update = torch.randn(2, rows, cols)
        torch.testing.assert_close(
            compiled(update, 5), torch_gram_newton_schulz(update, 5)
        )


@pytest.mark.parametrize(
    'bad',
    [
        {'muon': 'padded', 'ns_cuda_graph': True},
        {'linear': 'unknown'},
        {'muon': 'cublas', 'newton_schulz': 'auto_gram'},
        {'muon': 'triton', 'gram_cuda_graph': True},
        {'layout': 'active_hidden', 'gram_split_k': 2},
        {'layout': 'active_grouped_first', 'linear': 'triton'},
        {'layout': 'active_grouped_first', 'gram_split_k': True},
        {
            'layout': 'active_hidden',
            'first': {'muon': 'cublas', 'gram_cuda_graph': True},
        },
    ],
)
def test_conflicting_kernels(bad):
    with pytest.raises((TypeError, ValueError)):
        KernelConfig.parse(bad)


def test_matrix_validates_and_has_baselines():
    seen = set()
    for workload, case, _, cfg in sweep.jobs(WORKLOADS):
        assert cfg['compile_model'] is True
        assert not cfg.get('compile_model_first_block')
        assert not cfg.get('compile_model_numerical_embeddings')
        key = workload, json.dumps(cfg, sort_keys=True)
        assert key not in seen
        seen.add(key)
        plan = KernelConfig.parse(cfg['kernels'])
        assert cfg['compile_optimizer_muon_newton_schulz'] == (
            plan.muon in ('padded', 'torch') and plan.layout != 'active_grouped_first'
        )
        kwargs = run.build_train_kwargs(
            cfg, {'task': 'regression', 'cat_cardinalities': [], 'target_std': 1}, {}, 1
        )
        kwargs['device'] = torch.device('cuda')
        kwargs['max_pack_size'] = cfg['n_models']
        plan.validate(SimpleNamespace(**kwargs))
    assert len(seen) == 3664
    assert {
        name
        for name, case, _, _ in sweep.jobs(WORKLOADS, True)
        if case == 'native-padded-indexed-skip0'
    } == set(WORKLOADS)


def test_busy_gpu_guard(monkeypatch):
    monkeypatch.setattr(
        sweep.subprocess, 'check_output', lambda *a, **kw: '123456789\n'
    )
    with pytest.raises(SystemExit, match='another compute process'):
        sweep.check_gpu('GPU-test', initial=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize(
    'kernels',
    [
        {},
        {'linear': 'triton', 'muon': 'triton', 'ns_cuda_graph': True},
        {'first_linear': 'coo_z', 'hidden_linear': 'triton', 'output_linear': 'native'},
        {
            'layout': 'active_hidden',
            'first': {'linear': 'triton', 'muon': 'triton', 'ns_cuda_graph': True},
        },
        {
            'layout': 'active_grouped_first',
            'newton_schulz_algorithm': 'gram',
            'gram_split_k': 2,
            'square_epilogue': 'relu_dropout',
        },
    ],
)
def test_kernel_training(tmp_path, kernels):
    cfg = json.loads((sweep.ROOT / 'synthetic_small.json').read_text())
    cfg.update(
        kernels=kernels,
        depth_min=2,
        n_models=4,
        embedding_dims=[2, 4, 8],
        init_scale=[0.1, 0.2],
        max_epochs=1,
        profile_epoch=1,
    )
    cfg['synthetic'].update(n_train=2048, n_val=512, n_test=512)
    path = tmp_path / 'workload.json'
    path.write_text(json.dumps(cfg))
    result = run.main(
        [
            str(path),
            '--profile',
            'timing',
            '--steps',
            '3',
            '--warmup',
            '1',
            '--out',
            str(tmp_path / 'run'),
        ]
    )
    assert result['training_loop_steps'] == 4
    dispatch = result['train_profile']['kernel_dispatch']
    if kernels.get('layout', 'padded') != 'padded':
        assert dispatch['active_calls'] >= 4
    if kernels.get('first', kernels).get('ns_cuda_graph'):
        assert dispatch['layers'][0]['replays'] == 4
    assert result['ensemble_metrics']['val']['rmse'] > 0


def test_sweep_summary(tmp_path):
    from common.sweep_status import read_rows

    (tmp_path / 'compile-model').touch()
    (tmp_path / 'gpu.txt').write_text('GPU-test')
    for idx, (workload, case, family, cfg) in enumerate(
        sweep.jobs(['california'], True)
    ):
        path = tmp_path / workload / case / 'status.json'
        path.parent.mkdir(parents=True)
        record = {
            'workload': workload,
            'case': case,
            'family': family,
            'config': cfg,
            'gpu': 'GPU-test',
            'status': 'ok' if idx < 2 else 'error',
            'step_ms': [2.0, 1.0, None][idx],
        }
        path.write_text(json.dumps(record))
        if idx == 2:
            break
    planned, rows = read_rows(tmp_path, 'california', pilot_only=True)
    assert planned == 43
    assert {row['speedup'] for row in rows} == {1, 2, None}
    assert all(row['compile_model'] for row in rows)
    assert next(row for row in rows if row['case'] == sweep.BASELINE)['speedup'] == 1
    (tmp_path / 'gpu.txt').write_text('GPU-other')
    with pytest.raises(ValueError, match='Inconsistent run identity'):
        read_rows(tmp_path, 'california')


def test_sweep_rejects_eager_and_unmeasured_graphs(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r'requires torch\.compile'):
        sweep.measure({'compile_model': False}, tmp_path)
    stats = {'forward_graphs': 0, 'timed_graphs': 0}
    report = {
        'training_loop_steps': 20,
        'train_profile': {
            'window_complete': True,
            'kernel_dispatch': {'compilation': stats},
        },
    }
    monkeypatch.setattr(run, 'main', lambda args: report)
    with pytest.raises(RuntimeError, match='No model graphs'):
        sweep.measure({'compile_model': True}, tmp_path)
    stats.update(forward_graphs=1, timed_graphs=1)
    with pytest.raises(RuntimeError, match='during measured steps'):
        sweep.measure({'compile_model': True}, tmp_path)


def test_compile_baseline_cannot_resume_eager_directory(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sweep, 'check_gpu', lambda *args, **kwargs: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-test')
    monkeypatch.setattr(sys, 'argv', ['sweep', '--out', str(tmp_path)])
    (tmp_path / 'gpu.txt').write_text('GPU-test')
    with pytest.raises(SystemExit, match='fresh output directory'):
        sweep.main()


def test_legacy_baseline_status(tmp_path):
    from common.sweep_status import read_rows

    (tmp_path / 'gpu.txt').write_text('GPU-test')
    workload, case, family, cfg = next(sweep.jobs(['california']))
    del cfg['compile_model'], cfg['compile_optimizer_muon_newton_schulz']
    path = tmp_path / workload / case / 'status.json'
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                'workload': workload,
                'case': case,
                'family': family,
                'config': cfg,
                'gpu': 'GPU-test',
                'status': 'ok',
                'step_ms': 2.0,
            }
        )
    )
    total, rows = read_rows(tmp_path, workload)
    assert total == 1487
    assert len(rows) == 1
    assert not rows[0]['compile_model']
    (tmp_path / 'compile-model').touch()
    with pytest.raises(ValueError, match='settings changed'):
        read_rows(tmp_path, workload)
