"""Independently validate isolated worktree reports and collect comparable rows."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKTREES = ('h1-preflight', 'h2-h6-embeddings', 'h3-fused', 'h4-compact', 'h5-widths')
PHASES = ('gather', 'forward', 'loss', 'backward', 'optimizer', 'zero_grad')


def collect():
    expected = json.loads(
        (
            ROOT
            / 'dev/veleboks/configs/homecredit-default-diverse-embeddings-grouped.json'
        ).read_text()
    )
    records = []
    data_reference = None
    architecture_reference = None
    for wt in WORKTREES:
        tree = ROOT.parent / wt
        for path in sorted(
            tree.glob('dev/veleboks/artifacts/runs/*/output/benchmark/summary.json')
        ):
            summary = json.loads(path.read_text())
            case = summary['case']
            out = path.parent
            manifest_path = path.parents[2] / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            assert manifest['commit'].startswith('9e88871'), manifest_path
            reports = []
            for i, label in enumerate(('baseline', case, case, 'baseline')):
                r = json.loads((out / f'{i}-{label}' / 'report.json').read_text())
                assert r['config'] == expected, (path, 'config')
                env = r['environment']
                assert (
                    env['torch'] == '2.14.0+cu126'
                    and env['gpu_uuid'].removeprefix('GPU-')
                    == 'fe2d8dfd-06f2-a5c4-a7fd-4a5f23947005'
                ), env
                assert r['stopped_after_profile'] and r['training_loop_steps'] == 63
                assert all(
                    r['train_profile']['phase_ms'][p]['count'] == 40 for p in PHASES
                )
                if data_reference is None:
                    data_reference = r['data_hashes']
                    architecture_reference = r['sampled_hyperparameters']
                assert (
                    r['data_hashes'] == data_reference
                    and r['sampled_hyperparameters'] == architecture_reference
                )
                if reports:
                    assert r['environment'] == reports[0]['environment']
                active = 0
                for line in (out / f'{i}-processes.log').read_text().splitlines():
                    f = line.split()
                    if (
                        len(f) >= 5
                        and f[0].isdigit()
                        and any(x.isdigit() and int(x) > 0 for x in f[3:5])
                    ):
                        assert int(f[1]) == r['pid'], (path, line)
                        active += 1
                assert active, (path, 'no own GPU activity')
                log = (out / f'{i}.log').read_text()
                assert (
                    'memory allocation failed with OOM' not in log
                    and 'OutOfMemoryError' not in log
                )
                reports.append(r)
            row = {
                'case': case,
                'worktree': str(tree),
                'run_id': manifest['run_id'],
                'source_manifest': str(manifest_path),
                'raw_summary': str(path),
                'config_sha256': hashlib.sha256(
                    (
                        ROOT
                        / 'dev/veleboks/configs'
                        / 'homecredit-default-diverse-embeddings-grouped.json'
                    ).read_bytes()
                ).hexdigest(),
                'independently_validated': True,
            }
            for label, idx in [('baseline', (0, 3)), ('candidate', (1, 2))]:
                row[label] = {
                    'wall_ms': statistics.fmean(
                        reports[i]['active_wall_ms_per_step'] for i in idx
                    ),
                    'forward_ms': statistics.fmean(
                        reports[i]['train_profile']['phase_ms']['forward']['mean']
                        for i in idx
                    ),
                    'backward_ms': statistics.fmean(
                        reports[i]['train_profile']['phase_ms']['backward']['mean']
                        for i in idx
                    ),
                    'optimizer_ms': statistics.fmean(
                        reports[i]['train_profile']['phase_ms']['optimizer']['mean']
                        for i in idx
                    ),
                    'peak_mib': max(
                        reports[i]['active_peak_allocated_mib'] for i in idx
                    ),
                    'wall_windows_ms': [
                        reports[i]['active_wall_ms_per_step'] for i in idx
                    ],
                }
            row['wall_reduction_percent'] = 100 * (
                1 - row['candidate']['wall_ms'] / row['baseline']['wall_ms']
            )
            row['forward_reduction_percent'] = 100 * (
                1 - row['candidate']['forward_ms'] / row['baseline']['forward_ms']
            )
            records.append(row)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--out',
        type=Path,
        default=ROOT / 'dev/veleboks/results/hypotheses-20261203/comparison.json',
    )
    a = p.parse_args()
    rows = collect()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                'protocol': json.loads(
                    (ROOT / 'dev/veleboks/configs/hypothesis-protocol.json').read_text()
                ),
                'records': rows,
            },
            indent=2,
        )
        + '\n'
    )
    for r in rows:
        print(
            r['case'],
            r['run_id'],
            'forward',
            round(r['baseline']['forward_ms'], 3),
            '->',
            round(r['candidate']['forward_ms'], 3),
            'wall',
            round(r['baseline']['wall_ms'], 3),
            '->',
            round(r['candidate']['wall_ms'], 3),
            'reduction',
            round(r['wall_reduction_percent'], 3),
        )


if __name__ == '__main__':
    main()
