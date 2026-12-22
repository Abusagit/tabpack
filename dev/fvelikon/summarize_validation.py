"""Export paired training results with a native validation target per workload."""

import argparse
import csv
import json
from pathlib import Path


def summarize(root):
    for path in sorted(root.glob('*/*/native/result.json')):
        folder = path.parents[1]
        baseline = json.loads(path.read_text())
        # Both runner metrics are minimized. Use the best native validation
        # value, without inspecting the test set or tuning an acceptance margin.
        target = baseline['val']
        for result in sorted(folder.glob('*/result.json')):
            row = json.loads(result.read_text())
            for key in ('gpu', 'environment', 'data_hashes', 'members', 'metric'):
                if row[key] != baseline[key]:
                    raise ValueError(f'Unmatched {key} in {result}')
            if (
                folder.parent.name == 'shrink'
                and row['active_ids'] != baseline['active_ids']
            ):
                raise ValueError(f'Different removal schedule in {result}')
            if not row['predictor_roundtrip'] or not row['config']['compile_model']:
                raise ValueError(f'Unchecked result {result}')
            if row.get('recompile_limit') != baseline.get('recompile_limit'):
                raise ValueError(f'Different recompilation limit in {result}')
            for flag in ('dynamic_pack', 'compile_gather'):
                if row['config']['kernels'].get(flag) != baseline['config'][
                    'kernels'
                ].get(flag):
                    raise ValueError(f'Different {flag} in {result}')
            dispatch = row['profile']['kernel_dispatch']
            if dispatch.get('fallbacks'):
                raise ValueError(f'Unexpected fallback in {result}')
            hits = [
                p['elapsed_s'] for p in row['validation_curve'] if p['value'] <= target
            ]
            selections = [
                op['selection_wall_ms']
                for plan in dispatch.get('autotune', [])
                for op in plan['operations'].values()
            ]
            epochs = row['epoch_timings']
            if len(epochs) != len(row['active_ids']):
                raise ValueError(f'Missing epoch samples in {result}')
            yield {
                'experiment': folder.parent.name,
                'workload': folder.name,
                'variant': result.parent.name,
                'layout': row['config']['kernels']['layout'],
                'epochs': len(epochs),
                'train_steps': row['train_steps'],
                'train_s': row['train_s'],
                'peak_mib': row['train_peak_mib'],
                'metric': row['metric'],
                'val': row['val'],
                'test': row['test'],
                'native_val_target': target,
                'dynamic_pack': row['config']['kernels'].get('dynamic_pack', False),
                'recompile_limit': row.get('recompile_limit'),
                'compile_gather': row['config']['kernels'].get('compile_gather', False),
                'time_to_target_s': min(hits, default=None),
                'cached_tuning_ms': sum(selections),
                'cached_choices': len(selections),
                'active_counts': '|'.join(str(len(x)) for x in row['active_ids']),
                **{
                    name: '|'.join(str(round(x[name], 4)) for x in epochs)
                    for name in (
                        'first_ms',
                        'steps_11_20_ms_per_step',
                        'graphs',
                        'breaks',
                    )
                },
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    rows = list(summarize(args.root))
    if not rows:
        parser.error('No completed baseline runs found')
    with args.csv.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
