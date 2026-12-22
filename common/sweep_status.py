"""Summarize completed sweep cases without loading Torch or using a GPU."""

import argparse
import csv
import json
import math
from pathlib import Path

from common.kernel_matrix import (
    BASELINE,
    WORKLOADS,
    cases,
    comparison_cases,
    legacy_cases,
    pilot,
)


def read_rows(root, workload, *, pilot_only=False):
    base = json.loads(
        (Path(__file__).parent / 'configs' / f'{workload}.json').read_text()
    )
    gpu = (root / 'gpu.txt').read_text().strip()
    rows = []
    total = 0
    native = None
    compare = (root / 'comparison').exists()
    if compare and pilot_only:
        raise ValueError('The comparison suite is separate from the pilot')
    matrix = (
        comparison_cases(base)
        if compare
        else (cases() if (root / 'compile-model').exists() else legacy_cases())
    )
    # Avoid thousands of negative lookups on a network filesystem.
    # Ignore incomplete runs without an atomically published status.
    available = {p.parent.name: p for p in (root / workload).glob('*/status.json')}
    for family, name, scope, overrides, _ in matrix:
        if scope == 'embeddings' and not base.get('embedding_dims'):
            continue
        if pilot_only and not pilot(family, overrides):
            continue
        total += 1
        path = available.get(name)
        if path is None:
            continue
        result = json.loads(path.read_text())
        if (result['workload'], result['case'], result['gpu']) != (workload, name, gpu):
            raise ValueError(f'Inconsistent run identity in {path}')
        requested = overrides['kernels']
        expected = {
            **base,
            **overrides,
            'use_cublas_muon': requested.get('first', requested).get('muon')
            == 'cublas',
        }
        if result['config'] != expected:
            raise ValueError(f'Workload or kernel settings changed for {path}')
        if (
            name == ('padded-native' if compare else BASELINE)
            and result['status'] == 'ok'
        ):
            native = result['step_ms']
        dispatch = result.get('dispatch', {})
        layers = dispatch.get('layers', [])
        rows.append(
            {
                'workload': workload,
                'case': name,
                'family': family,
                'status': result['status'],
                'gpu': gpu,
                'compile_model': expected.get('compile_model', False),
                'compile_ns': expected.get(
                    'compile_optimizer_muon_newton_schulz', False
                ),
                'forward_graphs': dispatch.get('compilation', {}).get('forward_graphs'),
                'graph_breaks': dispatch.get('compilation', {}).get('graph_breaks'),
                'timed_graphs': dispatch.get('compilation', {}).get('timed_graphs'),
                'step_ms': result.get('step_ms'),
                **{
                    f'{phase}_ms': result.get('phase_means_ms', {}).get(phase)
                    for phase in (
                        'gather',
                        'forward',
                        'loss',
                        'backward',
                        'optimizer',
                        'zero_grad',
                    )
                },
                'speedup': None,
                'peak_mib': result.get('peak_mib'),
                'reserved_mib': result.get('reserved_mib'),
                'wall_s': result.get('wall_s'),
                'active_fallbacks': dispatch.get('fallbacks'),
                'replays': sum(layer.get('replays', 0) for layer in layers),
                'bx': '|'.join(str(layer['bx']) for layer in layers if 'bx' in layer),
                'error': result.get('error'),
            }
        )
    if native:
        for row in rows:
            if row['status'] == 'ok' and row['step_ms']:
                row['speedup'] = native / row['step_ms']
    return total, rows


def select_config(root, workload, rows):
    """Pick a measured configuration for this exact input, including native."""
    good = []
    reference = None
    for row in rows:
        if not (
            row['status'] == 'ok'
            and row['compile_model']
            and row['forward_graphs']
            and row['timed_graphs'] == 0
            and not row['active_fallbacks']
            and row['step_ms']
            and math.isfinite(row['step_ms'])
            and row['step_ms'] > 0
        ):
            continue
        path = root / workload / row['case']
        report = json.loads((path / 'report.json').read_text())
        status = json.loads((path / 'status.json').read_text())
        cfg = status['config']
        profile = report['train_profile']
        if (
            report['config'] != cfg
            or report['training_loop_steps'] != 20
            or not profile['window_complete']
            or profile['kernel_dispatch'] != status['dispatch']
            or report['environment']['gpu_uuid'].removeprefix('GPU-')
            != row['gpu'].removeprefix('GPU-')
        ):
            raise ValueError(f'Inconsistent benchmark report in {path}')
        inputs = (
            report['data_hashes'],
            report['sampled_hyperparameters'],
            report['environment'],
        )
        if reference is not None and inputs != reference:
            raise ValueError(f'Inconsistent data, members or environment in {path}')
        reference = inputs
        dispatch = report['train_profile']['kernel_dispatch']
        if row['family'] != 'padded' and dispatch.get('active_calls') != 20:
            continue
        if cfg['kernels'].get('backbone_autotune') and not dispatch.get('autotune'):
            continue
        # Gram-only replay can be enabled on a shape where the heuristic
        # selects standard iterations for every layer. Its non-replay twin
        # already covers that implementation in the comparison.
        if (
            cfg['kernels'].get('ns_cuda_graph') or cfg['kernels'].get('gram_cuda_graph')
        ) and not row['replays']:
            continue
        good.append((row['step_ms'], row['case'], cfg))
    if not any(item[1] == 'padded-native' for item in good):
        raise ValueError(f'Missing valid native baseline for {workload}')
    return min(good, key=lambda x: x[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--workload', choices=WORKLOADS, action='append')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument(
        '--select',
        type=Path,
        help='Export winning workload JSON files from a completed --compare sweep',
    )
    args = parser.parse_args()
    rows = []
    total = 0
    failed = 0
    print(f'{"Workload":25} {"OK":>6} {"Failed":>7} {"Pending":>8} {"Planned":>8}')
    for workload in args.workload or WORKLOADS:
        count, group = read_rows(args.root, workload, pilot_only=args.pilot)
        ok = sum(r['status'] == 'ok' for r in group)
        if args.select:
            if not (args.root / 'comparison').exists() or len(group) < count:
                parser.error(
                    f'Selection requires a completed comparison for {workload}'
                )
            ms, case, cfg = select_config(args.root, workload, group)
            args.select.mkdir(parents=True, exist_ok=True)
            (args.select / f'{workload}.json').write_text(
                json.dumps(cfg, indent=2) + '\n'
            )
            print(f'{workload} fastest measured setting {case} ({ms:.3f} ms)')
        print(
            f'{workload:25} {ok:6} {len(group) - ok:7} {count - len(group):8} {count:8}'
        )
        rows.extend(group)
        total += count
        failed += len(group) - ok
    pending = total - len(rows)
    print(f'{"Total":25} {len(rows) - failed:6} {failed:7} {pending:8} {total:8}')
    if args.csv and rows:
        with args.csv.open('w', newline='') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator='\n'
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
