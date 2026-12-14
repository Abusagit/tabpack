"""Validate and export the three-dataset fused model ABBA run."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run = ROOT / 'dev/veleboks/artifacts/runs' / args.run_id
    assert (run / 'exit-code.txt').read_text().strip() == '0'
    correctness = load(run / 'output/model-correctness.json')
    assert correctness['device'] == 'cuda' and correctness['passed']
    manifest = load(run / 'manifest.json')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    result = {
        'run_id': args.run_id,
        'correctness': correctness,
        'cases': {},
        'source_hashes': {
            f['path']: f['sha256']
            for f in manifest['files']
            if f['path'].startswith('dev/veleboks/hypotheses/')
        },
    }
    for path, digest in result['source_hashes'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    environment = None
    for dataset in ('homecredit-default', 'maps-routing', 'california'):
        source = run / 'output' / dataset
        summary = load(source / 'summary.json')
        dest = out / dataset
        dest.mkdir(exist_ok=True)
        reports = []
        for index in range(4):
            case = 'fused_model' if index in (1, 2) else 'baseline'
            path = source / f'{index}-{case}/report.json'
            report = load(path)
            if environment is None:
                environment = report['environment']
            assert report['environment'] == environment
            assert report['stopped_after_profile']
            assert report['variant'] == (
                'fused-embeddings' if index in (1, 2) else 'native'
            )
            steps = 20 if dataset == 'california' else 40
            assert report['training_loop_steps'] == steps + 23
            assert all(
                p['count'] == steps
                for p in report['train_profile']['phase_ms'].values()
            )
            if index in (1, 2):
                assert report['kernel_dispatch']['fused_forward_calls'] == steps + 23
            if reports:
                for key in ('config', 'sampled_hyperparameters', 'data_hashes'):
                    assert report[key] == reports[0][key], (dataset, key)
            active = 0
            for line in (source / f'{index}-processes.log').read_text().splitlines():
                fields = line.split()
                if (
                    len(fields) >= 5
                    and fields[0].isdigit()
                    and any(x.isdigit() and int(x) > 0 for x in fields[3:5])
                ):
                    assert int(fields[1]) == report['pid'], line
                    active += 1
            assert active
            text = (source / f'{index}.log').read_text()
            assert (
                'OutOfMemoryError' not in text
                and 'memory allocation failed with OOM' not in text
            )
            reports.append(report)
            shutil.copy2(path, dest / (path.parent.name + '.json'))
        shutil.copy2(source / 'summary.json', dest / 'summary.json')
        result['cases'][dataset] = summary
    result['environment'] = environment
    assert environment['gpu_uuid'] == '53eaee12-1803-f8da-7399-ccdbfda91a18'
    shutil.copy2(run / 'manifest.json', out / 'manifest.json')
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(
        json.dumps(
            {
                name: {
                    'baseline_ms': v['baseline']['wall_ms'],
                    'candidate_ms': v['candidate']['wall_ms'],
                    'reduction_percent': v['wall_reduction_percent'],
                }
                for name, v in result['cases'].items()
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
