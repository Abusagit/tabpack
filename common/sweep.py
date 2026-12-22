"""Run the integration matrix on one idle GPU. Resume by reusing the output path."""

import argparse
import gc
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from common.kernel_matrix import BASELINE, WORKLOADS, cases, comparison_cases, pilot
from tabpackage._kernels.config import KernelConfig

ROOT = Path(__file__).parent / 'configs'
PHASES = ('gather', 'forward', 'loss', 'backward', 'optimizer', 'zero_grad')


def jobs(workloads, pilot_only=False):
    """Run each case against all target datasets before the next case."""
    configs = {
        name: json.loads((ROOT / f'{name}.json').read_text()) for name in workloads
    }
    # Measure matched baselines and the leading eager candidates first.
    priority = [
        BASELINE,
        'active-relu_dropout-relu_dropout-gram-k2-t64',
        'native-torch_gram-indexed-skip1',
        'triton-padded-indexed-skip0',
        'hidden-relu_dropout-native-padded',
        'native-cublas_auto-indexed-skip0',
    ]

    def order(row):
        family, name, _, overrides, _ = row
        if name in priority:
            return priority.index(name)
        return len(priority) + int(not pilot(family, overrides))

    for family, name, scope, overrides, _ in sorted(cases(), key=order):
        if pilot_only and not pilot(family, overrides):
            continue
        settings = KernelConfig.parse(overrides['kernels'])
        for workload, base in configs.items():
            if scope == 'embeddings' and not base.get('embedding_dims'):
                continue
            config = {**base, **overrides, 'use_cublas_muon': settings.muon == 'cublas'}
            yield workload, name, family, config


def comparison_jobs(workloads):
    for w in workloads:
        base = json.loads((ROOT / f'{w}.json').read_text())
        for family, name, _, overrides, _ in comparison_cases(base):
            cfg = {**base, **overrides}
            cfg['use_cublas_muon'] = KernelConfig.parse(cfg['kernels']).muon == 'cublas'
            yield w, name, family, cfg


def check_gpu(uuid, *, initial=False):
    def query(command):
        return subprocess.check_output(
            ['nvidia-smi', '-i', uuid, command, '--format=csv,noheader,nounits'],
            text=True,
        ).strip()

    if not uuid.startswith('GPU-') or ',' in uuid:
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to one authorized GPU UUID')
    pids = set(query('--query-compute-apps=pid').split())
    if pids - {str(os.getpid())}:
        raise SystemExit(
            'GPU has another compute process. Stopped before recording a result.'
        )
    if initial:
        used, util = map(
            int, query('--query-gpu=memory.used,utilization.gpu').split(',')
        )
        if pids or util or used > 64:
            raise SystemExit('GPU is busy. No work launched.')


def measure(cfg, directory):
    from common import run

    if not cfg.get('compile_model'):
        raise ValueError('This sweep requires torch.compile for every model')
    config = directory / 'input.json'
    config.write_text(json.dumps(cfg))
    report = run.main(
        [
            str(config),
            '--profile',
            'timing',
            '--epoch',
            '1',
            '--wait',
            '7',
            '--warmup',
            '3',
            '--steps',
            '10',
            '--num-steps',
            '20',
            '--sparsity',
            '--out',
            str(directory),
        ]
    )
    profile = report['train_profile']
    if not profile['window_complete'] or report['training_loop_steps'] != 20:
        raise ValueError('Incomplete training window')
    stats = profile['kernel_dispatch']['compilation']
    if not stats['forward_graphs']:
        raise RuntimeError('No model graphs compiled in the first forward pass')
    if stats['timed_graphs']:
        raise RuntimeError(f'Compilation during measured steps: {stats}')
    phases = {k: profile['phase_ms'][k]['mean'] for k in PHASES}
    return {
        'status': 'ok',
        'phase_means_ms': phases,
        'step_ms': sum(phases.values()),
        'peak_mib': report['train_peak_allocated_mib'],
        'reserved_mib': report['train_peak_reserved_mib'],
        'wall_s': report['train_wall_seconds'],
        'dispatch': profile['kernel_dispatch'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workload', choices=WORKLOADS, action='append')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    workloads = args.workload or WORKLOADS
    if args.compare and args.pilot:
        parser.error('Choose either --compare or --pilot')
    queue = list(
        comparison_jobs(workloads) if args.compare else jobs(workloads, args.pilot)
    )
    if args.compare:
        # Keep each comparison round balanced across datasets.
        order = list(dict.fromkeys(job[1] for job in queue))
        queue.sort(key=lambda job: order.index(job[1]))
    # Verify both model paths together per workload before the wider sweep.
    paired = 2 * len(workloads)
    queue[:paired] = sorted(queue[:paired], key=lambda job: workloads.index(job[0]))
    print('Planned workload/case pairs:', len(queue), flush=True)
    if args.dry_run:
        return
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    check_gpu(uuid, initial=True)
    import torch

    args.out.mkdir(exist_ok=True, parents=True)
    device = args.out / 'gpu.txt'
    if device.exists() and device.read_text() != uuid:
        raise SystemExit('Resume on the same GPU or choose a separate output directory')
    policy = args.out / 'compile-model'
    if device.exists() and not policy.exists():
        raise SystemExit('Choose a fresh output directory for compiled runs')
    comparison = args.out / 'comparison'
    if device.exists() and comparison.exists() != args.compare:
        raise SystemExit('Choose a separate output directory for --compare')
    if args.compare:
        comparison.touch()
    policy.touch()
    device.write_text(uuid)
    errors = 0
    for number, (workload, name, family, cfg) in enumerate(queue, 1):
        directory = args.out / workload / name
        path = directory / 'status.json'
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['config'] != cfg:
                raise SystemExit(f'Settings changed for {path}')
            if previous['status'] == 'ok' or not args.retry_errors:
                continue
        if shutil.disk_usage(args.out).free < 8 * 2**30:
            raise SystemExit('Low disk space. Resume after freeing space.')
        directory.mkdir(parents=True, exist_ok=True)
        check_gpu(uuid)
        print(f'[{number}/{len(queue)}] {workload} {name}', flush=True)
        start = time.time()
        try:
            result = measure(cfg, directory)
        except Exception as exc:  # noqa: BLE001 - record each failed experiment
            (directory / 'exception.txt').write_text(traceback.format_exc())
            result = {'status': 'error', 'error': repr(exc)[:700]}
        check_gpu(uuid)
        result.update(
            workload=workload,
            case=name,
            family=family,
            config=cfg,
            gpu=uuid,
            started=start,
            elapsed=time.time() - start,
        )
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(result) + '\n')
        temp.replace(path)
        print(result['status'], result.get('step_ms', result.get('error')), flush=True)
        errors = 0 if result['status'] == 'ok' else errors + 1
        if errors >= 8:
            raise SystemExit('Repeated failures. Check the per-case exception logs.')
        if any(cfg.get(k) for k in cfg if k.startswith('compile_')):
            torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
