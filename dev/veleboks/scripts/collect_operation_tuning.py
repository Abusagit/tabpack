"""Collect the fixed-device December 4 operation experiment and verify provenance."""

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKTREE = ROOT.parent / 'h3-fused'
RUNS = WORKTREE / 'dev/veleboks/artifacts/runs'
OUT = ROOT / 'dev/veleboks/results/op-tuning-20261204'
IDS = {
    'sweep': '20261204T104630Z-99be09ae',
    'mix': '20261204T105253Z-636d91a9',
    'standalone': '20261204T105423Z-b7f6b2d8',
    'fused': '20261204T105854Z-7d02fb8c',
    'compile_control': '20261204T110326Z-4f2a45c2',
    'correctness': '20261204T110757Z-d3ce8f84',
}


def read(path):
    return json.loads(path.read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {'run_ids': IDS, 'full_training': {}, 'micro': {}, 'sources': {}}
    reference = None
    for name in ('standalone', 'fused', 'compile_control'):
        source = RUNS / IDS[name] / 'output/benchmark'
        summary = read(source / 'summary.json')
        results['full_training'][name] = summary
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        for path in source.glob('*/report.json'):
            report = read(path)
            if reference is None:
                reference = report
            for key in (
                'config',
                'environment',
                'data_hashes',
                'sampled_hyperparameters',
            ):
                assert report[key] == reference[key], (name, key)
            assert (
                report['environment']['gpu_uuid']
                == '972b1ac9-5c27-384f-8f3b-b917fd06deba'
            )
            assert report['training_loop_steps'] == 63
            assert report['stopped_after_profile']
            assert all(
                p['count'] == 40 for p in report['train_profile']['phase_ms'].values()
            )
            index = path.parent.name.split('-')[0]
            log = source / f'{index}-processes.log'
            active = 0
            for line in log.read_text().splitlines():
                fields = line.split()
                if (
                    len(fields) >= 5
                    and fields[0].isdigit()
                    and any(x.isdigit() and int(x) > 0 for x in fields[3:5])
                ):
                    assert int(fields[1]) == report['pid'], line
                    active += 1
            assert active
            shutil.copy2(path, dest / (path.parent.name + '.json'))
            shutil.copy2(log, dest / log.name)
        shutil.copy2(source / 'summary.json', dest / 'summary.json')
    for name in ('sweep', 'mix'):
        micro = read(RUNS / IDS[name] / 'output/micro/summary.json')
        assert micro['gpu_isolation_verified']
        for family in micro['families'].values():
            assert all(v['correctness']['passed'] for v in family.values())
        shutil.copy2(
            RUNS / IDS[name] / 'output/micro/summary.json', OUT / f'{name}-micro.json'
        )
        results['micro'][name] = {
            family: {
                case: {'mean': v['mean'], 'correctness': v['correctness']}
                for case, v in cases.items()
            }
            for family, cases in micro['families'].items()
        }
        results['fixture_sha256'] = micro['fixture_sha256']
    correctness = read(RUNS / IDS['correctness'] / 'output/tuned-correctness.json')
    assert correctness['passed']
    results['correctness'] = correctness
    for module, names in [
        ('h3_tuned.py', ('mix', 'fused', 'correctness')),
        ('embedding_warp.py', ('sweep', 'standalone', 'correctness')),
    ]:
        path = 'dev/veleboks/hypotheses/' + module
        digest = hashlib.sha256((WORKTREE / path).read_bytes()).hexdigest()
        for name in names:
            manifest = read(RUNS / IDS[name] / 'manifest.json')
            assert (
                next(f['sha256'] for f in manifest['files'] if f['path'] == path)
                == digest
            ), (name, path)
        results['sources'][path] = digest
    for name, run in IDS.items():
        assert (RUNS / run / 'exit-code.txt').read_text().strip() == '0'
        shutil.copy2(RUNS / run / 'manifest.json', OUT / f'{name}-manifest.json')
    connection = sqlite3.connect(ROOT / 'artifacts/gpu-queue/queue.sqlite')
    connection.row_factory = sqlite3.Row
    jobs = [
        dict(r)
        for r in connection.execute(
            'select * from jobs where id between 35 and 40 order by started'
        )
    ]
    assert all(j['status'] == 'done' and j['exit_code'] == 0 for j in jobs)
    # Keep the collector usable with the local Python 3.9.
    assert all(
        a['ended'] <= b['started']
        for a, b in zip(jobs, jobs[1:])  # noqa: RUF007
    )
    results['queue_audit'] = {'jobs': jobs, 'no_overlap': True, 'all_success': True}
    results['validation'] = (
        'same device/config/data/hyperparameters; pmon own PID only; '
        '63 steps/40 active; measured source hashes match; '
        'queue intervals disjoint'
    )
    (OUT / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(results['validation'])
    for name, value in results['full_training'].items():
        print(
            name,
            value['baseline']['wall_ms'],
            value['candidate']['wall_ms'],
            value['wall_reduction_percent'],
        )


if __name__ == '__main__':
    main()
