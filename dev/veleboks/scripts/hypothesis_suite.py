"""Fixed Homecredit ABBA protocol. All training/profiling belongs to common.run."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CONFIG = 'dev/veleboks/configs/homecredit-default-diverse-embeddings-grouped.json'
PHASES = ('gather', 'forward', 'loss', 'backward', 'optimizer', 'zero_grad')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True)
    p.add_argument('--module', required=True)
    p.add_argument('--out', type=Path, default=Path('../output/benchmark'))
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--config', default=CONFIG)
    p.add_argument('--variant', default='native')
    p.add_argument('--profile', action='store_true')
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for i, case in enumerate(('baseline', a.case, a.case, 'baseline')):
        dest = out / f'{i}-{case}'
        command = [
            sys.executable,
            'dev/veleboks/scripts/hypothesis_entry.py',
            '--case',
            case,
            '--module',
            a.module,
            '--',
            a.config,
            '--variant',
            'native' if case == 'baseline' else a.variant,
            '--profile',
            'timing',
            '--epoch',
            '1',
            '--wait',
            '20',
            '--warmup',
            '3',
            '--steps',
            str(a.steps),
            '--stop-after-profile',
            '--out',
            str(dest),
        ]
        print('[suite]', i, case, flush=True)
        # Do not let a foreign workload that arrived between cases invalidate safety.
        from dev.veleboks.scripts.benchmark_common import wait_for_gpu

        wait_for_gpu(600, 1200)
        with (
            (out / f'{i}-processes.log').open('w') as telemetry,
            (out / f'{i}.log').open('w') as log,
        ):
            monitor = subprocess.Popen(
                [
                    'nvidia-smi',
                    'pmon',
                    '-i',
                    os.environ['CUDA_VISIBLE_DEVICES'],
                    '-s',
                    'u',
                    '-d',
                    '1',
                ],
                stdout=telemetry,
                stderr=subprocess.STDOUT,
            )
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(int(os.environ['TABPACK_GPU_LEASE_FD']),),
                )
            finally:
                monitor.terminate()
                monitor.wait()
        if completed.returncode:
            print((out / f'{i}.log').read_text()[-6000:], flush=True)
            raise RuntimeError(f'{case} exited {completed.returncode}')
        logtext = (out / f'{i}.log').read_text()
        if (
            'memory allocation failed with OOM' in logtext
            or 'OutOfMemoryError' in logtext
        ):
            raise RuntimeError('Reject recovered OOM timing')
        r = json.loads((dest / 'report.json').read_text())
        active = 0
        for line in (out / f'{i}-processes.log').read_text().splitlines():
            f = line.split()
            if (
                len(f) >= 5
                and f[0].isdigit()
                and any(x.isdigit() and int(x) > 0 for x in f[3:5])
            ):
                if int(f[1]) != r['pid']:
                    raise RuntimeError('Foreign GPU activity; reject case: ' + line)
                active += 1
        assert active, 'No active GPU PID samples'
        for key in ('environment', 'config', 'sampled_hyperparameters', 'data_hashes'):
            if reports:
                assert r[key] == reports[0][key], f'mismatched {key}'
        phases = r['train_profile']['phase_ms']
        assert r['stopped_after_profile'] and all(
            phases[k]['count'] == a.steps for k in PHASES
        )
        r['phase_sum_ms'] = sum(phases[k]['mean'] for k in PHASES)
        reports.append(r)
        print(
            '[suite]',
            case,
            'wall',
            r['active_wall_ms_per_step'],
            'phase_sum',
            r['phase_sum_ms'],
            flush=True,
        )
    summary = {
        'case': a.case,
        'module': a.module,
        'config_sha256': hashlib.sha256((ROOT / a.config).read_bytes()).hexdigest(),
        'config': reports[0]['config'],
        'environment': reports[0]['environment'],
        'protocol': {
            'order': ['baseline', a.case, a.case, 'baseline'],
            'wait': 20,
            'warmup': 3,
            'active': a.steps,
            'epoch': 1,
            'training': 'unmodified common.run',
            'primary': 'synchronized active-window wall ms/step',
        },
        'reports': [
            str(out / f'{i}-{r["hypothesis"]}' / 'report.json')
            for i, r in enumerate(reports)
        ],
    }
    for label, idx in [('baseline', (0, 3)), ('candidate', (1, 2))]:
        summary[label] = {
            'wall_ms': statistics.fmean(
                reports[i]['active_wall_ms_per_step'] for i in idx
            ),
            'phase_sum_ms': statistics.fmean(reports[i]['phase_sum_ms'] for i in idx),
            'peak_mib': max(reports[i]['active_peak_allocated_mib'] for i in idx),
            'wall_windows_ms': [reports[i]['active_wall_ms_per_step'] for i in idx],
            'phases_ms': {
                k: statistics.fmean(
                    reports[i]['train_profile']['phase_ms'][k]['mean'] for i in idx
                )
                for k in PHASES
            },
        }
    summary['wall_reduction_percent'] = 100 * (
        1 - summary['candidate']['wall_ms'] / summary['baseline']['wall_ms']
    )
    summary['forward_reduction_percent'] = 100 * (
        1
        - summary['candidate']['phases_ms']['forward']
        / summary['baseline']['phases_ms']['forward']
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    if a.profile:
        command = [
            sys.executable,
            'dev/veleboks/scripts/hypothesis_entry.py',
            '--case',
            a.case,
            '--module',
            a.module,
            '--',
            a.config,
            '--variant',
            a.variant,
            '--profile',
            'torch',
            '--epoch',
            '1',
            '--wait',
            '20',
            '--warmup',
            '1',
            '--steps',
            '3',
            '--stop-after-profile',
            '--no-torch-with-stack',
            '--no-torch-profile-memory',
            '--out',
            str(out / 'profile'),
        ]
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            pass_fds=(int(os.environ['TABPACK_GPU_LEASE_FD']),),
        )


if __name__ == '__main__':
    main()
