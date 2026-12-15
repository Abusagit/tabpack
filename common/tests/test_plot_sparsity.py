"""Plotting needs completed timing windows, but only speedups need pairs."""

import json
from copy import deepcopy

import pytest

from common.plot_sparsity import main, point, report_point


@pytest.fixture
def report():
    return {
        'name': 'small',
        'variant': 'native',
        'config': {'batch_size': 100},
        'environment': {'gpu_uuid': 'A'},
        'sampled_hyperparameters': [],
        'data_hashes': {},
        'train_profile': {
            'mode': 'timing',
            'window_complete': True,
            'num_steps': 2,
            'schedule': {'active': 2},
            'backbone_sparsity': [
                {
                    'epoch': 1,
                    'weights': {'padding_fraction': 0.25},
                    'gemm_macs_per_row': {'padding_fraction': 0.50},
                    'muon_macs_per_iteration': {'padding_fraction': 0.75},
                }
            ],
            'phase_ms': {
                name: {'count': 2, 'mean': ms, 'median': 1}
                for name, ms in {
                    'gather': 1,
                    'forward': 2,
                    'loss': 1,
                    'backward': 3,
                    'optimizer': 2,
                    'zero_grad': 1,
                    'eval': 200,
                }.items()
            },
        },
    }


def test_absolute_metrics(report):
    assert report_point(report, 'forward') == (50, 2)
    assert report_point(report, 'backward') == (50, 3)
    assert report_point(report, 'optimizer') == (75, 2)
    assert report_point(report, 'total') == (25, 100)


def test_paired_statistics(report):
    candidate = deepcopy(report)
    candidate['train_profile']['phase_ms']['backward'].update(mean=1, median=0.5)
    assert point(report, candidate, 'backward') == (50, 2)
    assert point(report, candidate, 'total') == (25, 1.25)
    candidate['data_hashes']['train'] = 'mismatch'
    with pytest.raises(ValueError, match='matched'):
        point(report, candidate, 'total')


@pytest.mark.parametrize('bad', ['truncated', 'missing', 'multiple', 'partial'])
def test_reject_ambiguous_measurements(report, bad):
    candidate = deepcopy(report)
    profile = candidate['train_profile']
    if bad == 'truncated':
        profile['window_complete'] = False
    elif bad == 'missing':
        del profile['backbone_sparsity']
    elif bad == 'multiple':
        profile['backbone_sparsity'] *= 2
    else:
        profile['phase_ms']['backward']['count'] = 1
    with pytest.raises(ValueError):
        report_point(candidate, 'total')
    with pytest.raises(ValueError):
        point(report, candidate, 'total')


def test_cli_accepts_multiple_absolute_reports_and_pairs(report, tmp_path):
    pytest.importorskip('matplotlib')
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(report))
    out = tmp_path / 'plot.svg'
    main(
        [
            '--report',
            str(path),
            '--report',
            str(path),
            '--phase',
            'total',
            '--out',
            str(out),
        ]
    )
    assert 'Steps/s' in out.read_text()
    main(['--pair', str(path), str(path), '--out', str(out)])
    assert 'Optimizer speedup' in out.read_text()
