"""Plot training speed or paired speedup against structural backbone padding."""

import argparse
import json
import math
from pathlib import Path

_STEP = ('gather', 'forward', 'loss', 'backward', 'optimizer', 'zero_grad')
_PADDING = {
    'forward': ('gemm_macs_per_row', 'Forward GEMM work'),
    'backward': ('gemm_macs_per_row', 'Forward GEMM work'),
    'optimizer': ('muon_macs_per_iteration', 'Standard Muon work'),
    'total': ('weights', 'Backbone weight'),
}


def _window(report):
    profile = report.get('train_profile', {})
    if (
        profile.get('mode') != 'timing'
        or not profile.get('window_complete')
        or len(profile.get('backbone_sparsity', [])) != 1
    ):
        raise ValueError('expected a completed timing window with one sparsity sample')
    return profile


def _padding(profile, phase):
    fraction = profile['backbone_sparsity'][0][_PADDING[phase][0]]['padding_fraction']
    if fraction is None or not 0 <= fraction <= 1:
        raise ValueError('undefined structural padding')
    return 100 * fraction


def _duration(profile, phase, statistic):
    # The six phases run once per step. Their means add, their medians do not.
    ms = 0
    for name in _STEP if phase == 'total' else (phase,):
        stats = profile['phase_ms'][name]
        if 'num_steps' in profile and stats.get('count') != profile['num_steps']:
            raise ValueError(f'incomplete phase measurements for {name}')
        ms += stats['mean' if phase == 'total' else statistic]
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError('expected a positive, finite duration')
    return ms


def report_point(report, phase):
    """Return padding percent and phase latency, or training steps/s for total."""
    profile = _window(report)
    ms = _duration(profile, phase, 'mean')
    y = 1000 / ms if phase == 'total' else ms
    return _padding(profile, phase), y


def point(baseline, candidate, phase):
    """Compare the same work on the same GPU, using single-phase medians as before."""
    a, b = map(_window, (baseline, candidate))

    def precision(run):
        cfg = run['config']
        return cfg.get('autocast', cfg.get('autocast_dtype', 'bfloat16'))

    if (
        precision(baseline) != precision(candidate)
        or a['schedule'] != b['schedule']
        or a.get('num_steps') != b.get('num_steps')
        or a['backbone_sparsity'] != b['backbone_sparsity']
        or baseline['environment']['gpu_uuid'] != candidate['environment']['gpu_uuid']
        or baseline['config']['batch_size'] != candidate['config']['batch_size']
        or baseline['data_hashes'] != candidate['data_hashes']
        or baseline['sampled_hyperparameters'] != candidate['sampled_hyperparameters']
    ):
        raise ValueError('expected matched timing windows')
    speedup = _duration(a, phase, 'median') / _duration(b, phase, 'median')
    return _padding(a, phase), speedup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        '--report',
        nargs='+',
        type=Path,
        action='extend',
        metavar='PATH',
        help='mean phase time (ms) or total steps/s from individual reports',
    )
    source.add_argument(
        '--pair',
        nargs=2,
        type=Path,
        action='append',
        metavar=('BASELINE', 'CANDIDATE'),
        help='speedup from matched reports',
    )
    parser.add_argument('--phase', choices=_PADDING, default='optimizer')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4.5), layout='constrained')
    ax = fig.subplots()
    for paths in args.pair or ((path,) for path in args.report):
        try:
            base = json.loads(paths[0].read_text())
            if args.pair:
                target = json.loads(paths[1].read_text())
                x, y = point(base, target, args.phase)
            else:
                target = base
                x, y = report_point(base, args.phase)
            epoch = base['train_profile']['backbone_sparsity'][0]['epoch']
        except (KeyError, OSError, ValueError) as error:
            parser.error(f'{paths}: {error}')
        label = f'{base["name"]} · {target.get("variant", "native")} · epoch {epoch}'
        ax.scatter(x, y, label=label, s=60)
    if args.pair:
        ax.axhline(1, color='gray', linestyle='--')
        ylabel = f'{args.phase.capitalize()} speedup (x)'
    elif args.phase == 'total':
        ylabel = 'Steps/s (timed training phases)'
    else:
        ylabel = f'Mean {args.phase} time (ms/step)'
    ax.set(xlabel=f'{_PADDING[args.phase][1]} padding (%)', ylabel=ylabel)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(args.out, dpi=150)


if __name__ == '__main__':
    main()
