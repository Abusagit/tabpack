"""CPU regression tests for pack accounting and CUDA allocator counters."""

import json
from copy import deepcopy

import pytest
import torch

from common.plot_sparsity import point
from common.profiling import Instrumenter, Schedule, training_memory
from common.sparsity import backbone_sparsity
from tabpackage.nn import CosineEmbeddingsPack, TabPack


@pytest.fixture
def model():
    return TabPack(
        n_numerical_features=2,
        categorical_cardinalities=[],
        d_out=1,
        n_blocks=[1, 2],
        d_block=[2, 4],
        dropout=0.0,
        pack_size=2,
        numerical_embeddings={
            'type': CosineEmbeddingsPack,
            'd_embedding': [2, 4],
            'init_scale': 1.0,
        },
        forward_impl='indexed',
    )


def test_sparsity_counts_interleaved_inputs_and_indexed_depth(model):
    s = backbone_sparsity(model)
    assert s['weights']['active'] == 2 * 4 + 4 * 8 + 4 * 4
    assert s['weights']['capacity'] == 2 * (4 * 8 + 4 * 4)
    assert s['gemm_macs_per_row']['capacity'] == 2 * 4 * 8 + 4 * 4
    assert s['muon_macs_per_iteration']['active'] == 40 + 320 + 192
    model.backbone.set_forward_impl('dense')
    dense = backbone_sparsity(model)
    assert dense['gemm_macs_per_row'] == s['weights']


def test_plot_requires_matched_reports(model):
    baseline = {
        'environment': {'gpu_uuid': 'one'},
        'data_hashes': {},
        'sampled_hyperparameters': [],
        'config': {'batch_size': 256},
        'train_profile': {
            'mode': 'timing',
            'window_complete': True,
            'schedule': {},
            'backbone_sparsity': [backbone_sparsity(model)],
            'phase_ms': {'forward': {'median': 6}},
        },
    }
    candidate = deepcopy(baseline)
    candidate['train_profile']['phase_ms']['forward']['median'] = 3
    assert point(baseline, candidate, 'forward') == pytest.approx((30, 2))
    candidate['environment']['gpu_uuid'] = 'another'
    with pytest.raises(ValueError, match='matched'):
        point(baseline, candidate, 'forward')


@pytest.fixture
def allocator(monkeypatch):
    mib = 2**20
    counters = {}
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: mib)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 2 * mib)

    def memory_stats():
        return {
            'allocated_bytes.all.current': counters.get('current', 1) * mib,
            'allocated_bytes.all.peak': counters['used'] * mib,
            'reserved_bytes.all.current': counters.get('reserved', 2) * mib,
            'reserved_bytes.all.peak': counters['held'] * mib,
            'inactive_split_bytes.all.current': counters.get('inactive', 0) * mib,
            'num_alloc_retries': counters.get('retries', 3),
        }

    monkeypatch.setattr(torch.cuda, 'memory_stats', memory_stats)
    monkeypatch.setattr(
        torch.cuda, 'reset_peak_memory_stats', lambda: counters.update(used=1, held=2)
    )
    monkeypatch.setattr(
        torch.cuda, 'max_memory_allocated', lambda: counters['used'] * mib
    )
    monkeypatch.setattr(
        torch.cuda, 'max_memory_reserved', lambda: counters['held'] * mib
    )
    return counters


def test_sparsity_follows_profile_window_and_removal(tmp_path, model, allocator):
    inst = Instrumenter('memory', tmp_path, Schedule(0, active=3, wait=1))
    inst.track_sparsity = True
    inst.attach_model(model)
    with training_memory(tmp_path, inst):
        for i in range(4):
            with inst.phase('gather'):
                pass
            inst.step_end()
            if i == 2:
                model.remove(pack_idx=torch.tensor([1]))
                inst.epoch_end()
    before, after = inst.summary()['backbone_sparsity']
    assert (before['epoch'], before['step'], before['pack_size']) == (1, 1, 2)
    assert (after['epoch'], after['step'], after['pack_size']) == (2, 3, 1)
    assert after['weights']['capacity'] == 48
    assert after['layers'][1]['gemm_macs_per_row']['padding_fraction'] is None


def test_training_peaks_include_before_during_and_after_window(tmp_path, allocator):
    inst = Instrumenter('memory', tmp_path, Schedule(0, active=1))
    with training_memory(tmp_path, inst) as peaks:
        allocator.update(used=15, held=16)
        with inst.phase('gather'):
            allocator.update(used=12, held=20)
        with inst.phase('forward'):
            allocator.update(used=2, held=5)
        inst.step_end()
        allocator.update(used=3, held=6)
    assert peaks == {'train_peak_allocated_mib': 15, 'train_peak_reserved_mib': 20}
    gather = inst.summary()['phase_memory_mib']['gather']
    assert (gather['max_peak'], gather['max_reserved_peak']) == (12, 20)
    with training_memory(tmp_path, None) as next_run:
        allocator.update(used=7, held=8)
    assert next_run == {'train_peak_allocated_mib': 7, 'train_peak_reserved_mib': 8}


def test_ordered_memory_samples_skip_wait_and_warmup(tmp_path, allocator):
    inst = Instrumenter('memory', tmp_path, Schedule(0, 1, wait=1, warmup=1, repeat=2))
    with training_memory(tmp_path, inst):
        for i in range(6):
            with inst.phase('gather'):
                allocator.update(
                    used=6, held=12, current=4, reserved=8, retries=i + 4, inactive=1.5
                )
            with inst.phase('forward'):
                allocator.update(used=7, held=10, current=1, reserved=2, inactive=0.25)
            inst.step_end()
            if i == 2:
                inst.epoch_end()
    report = inst.summary()
    rows = report['memory_samples_mib']
    assert [(r['epoch'], r['step'], r['cycle'], r['phase']) for r in rows] == [
        (1, 2, 0, 'gather'),
        (1, 2, 0, 'forward'),
        (2, 5, 1, 'gather'),
        (2, 5, 1, 'forward'),
    ]
    assert rows[0] == {
        'epoch': 1,
        'step': 2,
        'cycle': 0,
        'phase': 'gather',
        'allocated_before': 1,
        'allocated_peak': 6,
        'allocated_after': 4,
        'reserved_before': 2,
        'reserved_peak': 12,
        'reserved_after': 8,
        'inactive_split_after': 1.5,
        'allocation_retries': 1,
    }
    assert report['phase_memory_mib']['forward']['mean_after_minus_before'] == -3
    assert rows[1]['allocation_retries'] == 0


def test_oom_during_unprofiled_step_retains_original_if_write_fails(
    tmp_path, allocator
):
    inst = Instrumenter('memory', tmp_path, Schedule(5, active=1))
    original = torch.cuda.OutOfMemoryError('simulated')
    with (
        pytest.raises(torch.cuda.OutOfMemoryError) as caught,
        training_memory(tmp_path / 'missing', inst),
        inst.phase('forward'),
    ):
        raise original
    assert caught.value is original
    assert 'Could not save OOM diagnostics' in original.__notes__[0]


def test_oom_retains_recent_samples_and_location(tmp_path, allocator):
    inst = Instrumenter('memory', tmp_path, Schedule(0, active=15))
    with pytest.raises(torch.cuda.OutOfMemoryError), training_memory(tmp_path, inst):
        for _ in range(13):
            with inst.phase('gather'):
                pass
            inst.step_end()
        inst.epoch_end()
        with inst.phase('backward'):
            raise torch.cuda.OutOfMemoryError('simulated')
    diagnostic = json.loads((tmp_path / 'oom.json').read_text())
    assert diagnostic['failed_phase'] == 'backward'
    assert diagnostic['failed_step'] == 13
    assert diagnostic['failed_epoch'] == 2
    assert 'test_oom_retains_recent_samples_and_location' in diagnostic['traceback'][-1]
    recent = diagnostic['recent_memory_samples_mib']
    assert [r['step'] for r in recent] == list(range(1, 13))
    assert all(r['phase'] == 'gather' for r in recent)


def test_oom_warmup_preserves_error_if_counters_fail(tmp_path, allocator, monkeypatch):
    inst = Instrumenter('memory', tmp_path, Schedule(0, active=1, warmup=1))
    original = torch.cuda.OutOfMemoryError('simulated')

    def broken_stats():
        raise RuntimeError('counters unavailable')

    with (
        pytest.raises(torch.cuda.OutOfMemoryError) as caught,
        training_memory(tmp_path, inst),
        inst.phase('gather'),
    ):
        monkeypatch.setattr(torch.cuda, 'memory_stats', broken_stats)
        raise original
    assert caught.value is original
    diagnostic = json.loads((tmp_path / 'oom.json').read_text())
    assert diagnostic['failed_phase'] == 'gather'
    assert diagnostic['counter_error'] == 'counters unavailable'
    assert diagnostic['recent_memory_samples_mib'] == []


def test_oom_preserves_exception_and_writes_diagnostics(tmp_path, allocator):
    inst = Instrumenter('memory', tmp_path, Schedule(0, active=1))
    with (
        pytest.raises(torch.cuda.OutOfMemoryError, match='simulated'),
        training_memory(tmp_path, inst),
        inst.phase('optimizer'),
    ):
        raise torch.cuda.OutOfMemoryError('simulated')
    diagnostic = json.loads((tmp_path / 'oom.json').read_text())
    assert diagnostic['last_phase'] == 'optimizer'
    assert diagnostic['allocation_retries'] == 3
    assert diagnostic['reserved_mib'] == 2
