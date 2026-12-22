"""Benchmark custom TabPack implementations through the shared common harness."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

import common.run
from dev.nosorozhek.custom.compact_backbone import CompactMLPBackbonePack
from dev.nosorozhek.custom.compact_linear_pack import CompactGroupedLinearPack
from dev.nosorozhek.custom.compact_cosine_embeddings import CompactCosineEmbeddingsPack
from dev.nosorozhek.custom.experimental_tabpack import ExperimentalTabPack
from dev.nosorozhek.custom.triton_cosine_embeddings import TritonCosineEmbeddingsPack
from dev.nosorozhek.custom.compact_optim import CompactMuonPack
from dev.nosorozhek.custom.torch_gram_muon import TorchGramMuonAdamWPack
from dev.nosorozhek.custom.triton_linear_coo import (
    TritonCOOLinearPack,
    TritonCOOLinearPackHilbert,
    TritonCOOLinearPackZ,
)
from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from dev.nosorozhek.custom.triton_muon import TritonMuonAdamWPack

CONFIG_PATH = Path('common/configs/california.json')
# CONFIG_PATH = Path('common/configs/maps_routing.json')
OUTPUT_DIR: Path

_ORIGINAL_LINEAR = common.run.tabpackage.nn.LinearPack
_ORIGINAL_BACKBONE = common.run.tabpackage.nn.MLPBackbonePack
_ORIGINAL_TABPACK = common.run.tabpackage.nn.TabPack


class LinearCases(tuple, Enum):
    Original = ('', None)
    COO = ('coo', {'type': TritonCOOLinearPack})
    COOZ = ('coo-z', {'type': TritonCOOLinearPackZ})
    COOHilbert = ('coo-hilbert', {'type': TritonCOOLinearPackHilbert})
    Triton = (
        'linear',
        {
            'block_m': 64,
            'block_n': 64,
            'block_k': 64,
            'num_warps': 4,
            'num_stages': 2,
        },
    )

    CompactTriton = ('compact-linear', {**Triton[1], 'type': CompactGroupedLinearPack})


class MuonCases(tuple, Enum):
    Original = ('', None)
    Triton = (
        'muon',
        {
            'block_m': 64,
            'block_n': 64,
            'block_k': 64,
            'num_warps': 4,
            'num_stages': 2,
        },
    )
    Gram = (
        'gram-muon',
        {
            'block_m': 64,
            'block_n': 64,
            'block_k': 64,
            'num_warps': 4,
            'num_stages': 2,
            'newton_schulz_algorithm': 'gram',
        },
    )
    GramGraph = (
        'gram-graph-muon',
        {'newton_schulz_algorithm': 'gram', 'gram_cuda_graph': True},
    )
    TorchGram = ('torch-gram-muon', {'type': TorchGramMuonAdamWPack})
    CompactTriton = ('compact-muon', {**Triton[1], 'type': CompactMuonPack})
    CompactGram = ('compact-gram-muon', {**Gram[1], 'type': CompactMuonPack})
    CompactGramGraph = (
        'compact-gram-graph-muon',
        {**GramGraph[1], 'type': CompactMuonPack},
    )


class SkipUpdates(Enum):
    Skip = True
    NoSkip = False

    def __bool__(self) -> bool:
        return self.value


class CosineCases(tuple, Enum):
    Original = ('', None)
    Triton = ('compact-embeddings', TritonCosineEmbeddingsPack)
    CompactTriton = ('compact-embeddings', CompactCosineEmbeddingsPack)


REPEATS = 40
COMPILE_MODEL = True
CASE_CONFIGS = [
    (
        LinearCases.Original,
        MuonCases.Original,
        SkipUpdates.NoSkip,
        CosineCases.Original,
    ),
    (LinearCases.Triton, MuonCases.Gram, SkipUpdates.NoSkip, CosineCases.Original),
    (
        LinearCases.CompactTriton,
        MuonCases.CompactGram,
        SkipUpdates.NoSkip,
        CosineCases.Original,
    ),
    (LinearCases.Triton, MuonCases.GramGraph, SkipUpdates.NoSkip, CosineCases.Triton),
    (
        LinearCases.CompactTriton,
        MuonCases.CompactGramGraph,
        SkipUpdates.NoSkip,
        CosineCases.CompactTriton,
    ),
    (LinearCases.Triton, MuonCases.Triton, SkipUpdates.NoSkip, CosineCases.Triton),
    (
        LinearCases.CompactTriton,
        MuonCases.CompactTriton,
        SkipUpdates.NoSkip,
        CosineCases.CompactTriton,
    ),
    (LinearCases.Triton, MuonCases.Gram, SkipUpdates.NoSkip, CosineCases.Triton),
    (
        LinearCases.CompactTriton,
        MuonCases.CompactGram,
        SkipUpdates.NoSkip,
        CosineCases.CompactTriton,
    ),
]


def _install_case(
    linear: dict[str, Any] | None,
    muon: dict[str, Any] | None,
    skip_zero_updates: SkipUpdates,
    cosine_type: type | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    linear_type = (
        _ORIGINAL_LINEAR
        if linear is None
        else linear.get('type', TritonGroupedLinearPack)
    )
    muon_type = None if muon is None else muon.get('type', TritonMuonAdamWPack)
    if (linear_type is CompactGroupedLinearPack) != (muon_type is CompactMuonPack):
        raise ValueError('Compact linear and compact Muon must be selected together')

    if (
        cosine_type is CompactCosineEmbeddingsPack
        and linear_type is not CompactGroupedLinearPack
    ):
        raise ValueError(
            'Compact cosine embeddings require compact linear and compact Muon'
        )

    def variant(kwargs: dict[str, Any]) -> dict[str, Any]:
        nn = common.run.tabpackage.nn
        nn.LinearPack = linear_type
        nn.MLPBackbonePack = (
            CompactMLPBackbonePack
            if linear_type is CompactGroupedLinearPack
            else _ORIGINAL_BACKBONE
        )
        nn.TabPack = (
            _ORIGINAL_TABPACK
            if linear is None and muon is None and cosine_type is None
            else ExperimentalTabPack
        )
        if linear is not None:
            for key, value in linear.items():
                if key != 'type':
                    setattr(linear_type, key, value)
        if cosine_type is not None:
            model = kwargs['model']
            embeddings = model.get('numerical_embeddings')
            if embeddings is not None:
                if embeddings.get('type') not in (
                    nn.CosineEmbeddingsPack,
                    TritonCosineEmbeddingsPack,
                    CompactCosineEmbeddingsPack,
                ):
                    raise ValueError('Compact embeddings require CosineEmbeddingsPack')
                kwargs = {
                    **kwargs,
                    'model': {
                        **model,
                        'numerical_embeddings': {**embeddings, 'type': cosine_type},
                    },
                }

        optimizer = {
            **kwargs['optimizer'],
            'muon_skip_zero_updates': bool(skip_zero_updates),
        }
        if muon is not None:
            muon_options = dict(muon)
            muon_options.pop('type', None)
            optimizer['type'] = muon_type
            for key in ('block_m', 'block_n', 'block_k', 'num_warps', 'num_stages'):
                if key in muon_options:
                    setattr(muon_type, key, muon_options.pop(key))
            optimizer.update(muon_options)

        return {**kwargs, 'optimizer': optimizer}

    return variant


def _case_variant(name: str) -> str:
    return f'case_{name.replace("-", "_")}'


BENCHMARKS = [
    (
        '-'.join(
            filter(
                None,
                (
                    linear_name,
                    muon_name,
                    'skip' if skip_zero_updates else 'noskip',
                    cosine_name,
                ),
            )
        ),
        _install_case(linear, muon, skip_zero_updates, cosine_type),
    )
    for (linear_name, linear), (muon_name, muon), skip_zero_updates, (
        cosine_name,
        cosine_type,
    ) in CASE_CONFIGS
]


def _checkpoint_path(name: str, trace: bool = False) -> Path:
    directory = OUTPUT_DIR / 'benchmark' / 'checkpoints'
    directory /= 'traces' if trace else 'full-training'
    return directory / f'{name}.csv'


def _write_checkpoint(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.csv')
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def _read_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict('records')


def _run_case(
    name: str,
    round_number: int,
    trace: bool,
    config_path: Path,
    output_root: Path,
    checkpoint: Path,
    force: bool,
    options: dict[str, Any] | None = None,
) -> None:
    options = dict(options or {})
    variant = _case_variant(name)
    common.run.VARIANTS[variant] = dict(BENCHMARKS)[name]

    rows = [] if force else _read_checkpoint(checkpoint)
    completed = {(int(row['round']), int(row['rep'])) for row in rows}
    config = json.loads(config_path.read_text())
    config.update(
        dataset=config.get('dataset', 'california-sklearn'),
        compile_model=COMPILE_MODEL,
        name=f'{config.get("name", config_path.stem)}-{name}',
    )
    profile = options.get('profile', 'torch' if trace else 'none')
    repetitions_total = options.get('repeats', REPEATS)
    if options.get('num_steps', config.get('num_steps')) is not None:
        run_kind = 'step-budget'
    elif profile == 'none' or options.get('full_training'):
        run_kind = 'full-training'
    else:
        run_kind = 'profile-window'
    settings = {'config': config, 'options': options, 'profile': profile, 'case': name}
    settings_path = checkpoint.with_suffix('.settings.json')
    if checkpoint.exists() and not settings_path.exists():
        raise ValueError(
            f'Checkpoint lacks settings metadata: {checkpoint}; '
            'use a fresh output directory'
        )
    _check_settings(settings_path, settings)
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.json', prefix='tabpack-common-', delete=False
    ) as config_file:
        json.dump(config, config_file)
        worker_config = Path(config_file.name)

    try:
        repetitions = 1 if trace else (repetitions_total + 2 - round_number) // 2
        for rep in range(1, repetitions + 1):
            if (round_number, rep) in completed:
                print(f'{name} round {round_number} rep {rep}: checkpointed')
                continue

            output = output_root / name / f'round-{round_number}-rep-{rep}'
            args = [
                str(worker_config),
                '--profile',
                profile,
                '--variant',
                variant,
                '--out',
                str(output),
            ]
            args.extend(_common_args(options))
            report = common.run.main(args)
            row = {
                'module': name,
                'round': round_number,
                'rep': rep,
                'seconds': report['train_wall_seconds'],
                'run_kind': run_kind,
                'profile': profile,
                'training_loop_steps': report.get('training_loop_steps'),
                'requested_num_steps': report.get('requested_num_steps'),
                'training_loop_seconds': report.get('training_loop_seconds'),
                'report': str(output / 'report.json'),
                'rmse': (
                    report.get('ensemble_metrics', {})
                    .get('test', report.get('ensemble_metrics', {}).get('val', {}))
                    .get('rmse')
                ),
                'output': str(output),
            }
            profiling = report.get('train_profile', {})
            row['active_steps'] = profiling.get('num_steps')
            row['window_complete'] = profiling.get('window_complete')
            row['window_ms'] = profiling.get('window_ms')
            for group in ('phase_ms', 'layer_forward_ms'):
                for component, stats in profiling.get(group, {}).items():
                    for stat, value in stats.items():
                        row[f'{group}.{component}.{stat}'] = value
            rows = [
                existing
                for existing in rows
                if (int(existing['round']), int(existing['rep'])) != (round_number, rep)
            ]
            rows.append(row)
            _write_checkpoint(checkpoint, rows)
            print(f'{name} round {round_number} rep {rep}: checkpointed', flush=True)
    finally:
        worker_config.unlink()


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    summary = (
        table.groupby('module')
        .seconds.agg(
            runs='size',
            median_s='median',
            mean_s='mean',
            sample_std_s='std',
            sem_s='sem',
        )
        .rename(columns={'sample_std_s': 'std_s'})
    )
    table = table.sort_values('seconds').copy()
    groups = table.groupby('module')
    count = groups.seconds.transform('size')
    trim = (count + 19) // 20
    position = groups.cumcount()
    table['seconds'] = table.seconds.where(
        (position >= trim) & (position < count - trim)
    )
    trimmed = (
        table.groupby('module')
        .seconds.agg(mean_s='mean', sample_std_s='std', sem_s='sem')
        .rename(
            columns={
                'mean_s': 'mean_s_90%',
                'sample_std_s': 'std_s_90%',
                'sem_s': 'sem_s_90%',
            }
        )
    )
    return summary.join(trimmed)


def _check_settings(path: Path, settings: dict[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise ValueError(
                f'Incompatible benchmark settings in {path}; '
                'use a fresh output directory'
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(settings, sort_keys=True, indent=2) + '\n')
    temporary.replace(path)


def _common_args(options: dict[str, Any]) -> list[str]:
    result = []
    for name in (
        'num_steps', 'steps', 'wait', 'warmup', 'repeat', 'epoch', 'max_epochs'
    ):
        if options.get(name) is not None:
            result.extend(['--' + name.replace('_', '-'), str(options[name])])
    for name in ('full_training', 'layer_timings'):
        if options.get(name):
            result.append('--' + name.replace('_', '-'))
    return result


def _aggregate_checkpoints() -> pd.DataFrame:
    tables = [
        pd.read_csv(path)
        for path in sorted((OUTPUT_DIR / 'benchmark' / 'checkpoints').rglob('*.csv'))
        if 'traces' not in path.parts
        and not path.name.endswith('.tmp.csv')
        and path.stat().st_size > 0
    ]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if table.empty:
        return table
    table = table.sort_values(['module', 'round', 'rep'])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / 'benchmark.csv'
    summary_path = OUTPUT_DIR / 'benchmark_summary.csv'
    table.to_csv(output_path, index=False)
    groups = (
        ['run_kind', 'profile']
        if {'run_kind', 'profile'} <= set(table.columns) else []
    )
    summary = (
        table.groupby(groups, dropna=False).apply(
            lambda group: summarize(group.dropna(subset=['seconds']))
        )
        if groups else summarize(table.dropna(subset=['seconds']))
    )
    summary.to_csv(summary_path)
    active_columns = [
        column for column in table
        if column.startswith(('phase_ms.', 'layer_forward_ms.'))
    ]
    if active_columns:
        table.groupby([*groups, 'module'], dropna=False)[active_columns].agg(
            ['mean', 'std']
        ).to_csv(
            OUTPUT_DIR / 'benchmark_active_summary.csv'
        )
    print(summary.to_string())
    print(f'Wrote {output_path}')
    print(f'Wrote {summary_path}')
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir', type=Path, required=True, help='Benchmark output directory.'
    )
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument(
        '--repeats', type=int, default=REPEATS,
        help='Benchmark repetitions, separate from profiling --repeat cycles.',
    )
    parser.add_argument('--profile', choices=common.run.MODES)
    for flag in (
        'num-steps', 'steps', 'wait', 'warmup', 'repeat', 'epoch', 'max-epochs'
    ):
        parser.add_argument('--' + flag, type=int)
    parser.add_argument('--full-training', action='store_true')
    parser.add_argument('--layer-timings', action='store_true')
    parser.add_argument(
        '--trace', action='store_true', help='Capture common.run torch traces.'
    )
    parser.add_argument(
        '--case',
        action='append',
        help=(
            'Run only this configuration. May be repeated. '
            'Selected checkpoints are replaced.'
        ),
    )
    parser.add_argument(
        '--aggregate-only',
        action='store_true',
        help='Rebuild the aggregate CSVs from per-case checkpoints.',
    )
    args = parser.parse_args()
    if args.trace and args.profile not in (None, 'torch'):
        parser.error('--trace conflicts with --profile other than torch')
    profile = args.profile or ('torch' if args.trace else 'none')
    args.trace = profile == 'torch'
    if args.layer_timings and profile != 'timing':
        parser.error('--layer-timings requires --profile timing')
    if args.repeats < 0:
        parser.error('--repeats must be nonnegative')
    for name in ('num_steps', 'repeat', 'epoch', 'max_epochs'):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error('--' + name.replace('_', '-') + ' must be positive')
    for name in ('steps', 'wait', 'warmup'):
        if getattr(args, name) is not None and getattr(args, name) < 0:
            parser.error('--' + name + ' must be nonnegative')
    if args.steps == 0 and (args.wait or args.warmup or args.repeat not in (None, 1)):
        parser.error('--steps 0 cannot be combined with wait/warmup/repeat')
    options = {key: value for key, value in vars(args).items() if key in (
        'num_steps', 'steps', 'wait', 'warmup', 'repeat', 'epoch', 'max_epochs',
        'full_training', 'layer_timings', 'repeats'
    ) and value is not None}
    options['profile'] = profile
    global OUTPUT_DIR
    OUTPUT_DIR = args.output_dir

    names = [name for name, _ in BENCHMARKS]
    if len(set(names)) != len(names):
        parser.error('Benchmark case names must be unique')
    selected = names if args.case is None else args.case
    unknown = sorted(set(selected) - set(names))
    if unknown:
        parser.error(f'Unknown case(s): {", ".join(unknown)}')

    if args.aggregate_only:
        _aggregate_checkpoints()
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config_identity = json.loads(args.config.read_text())
    _check_settings(OUTPUT_DIR / 'benchmark' / 'settings.json', {
        'config': config_identity, 'options': options, 'trace': args.trace,
    })
    for name in selected:
        if args.case is not None:
            _checkpoint_path(name, args.trace).unlink(missing_ok=True)

    output_root = OUTPUT_DIR / 'benchmark' / 'common'
    output_root /= 'traces' if args.trace else 'full-training'
    rounds = (1,) if args.trace else (1, 2)
    try:
        for round_number in rounds:
            order = selected if round_number == 1 else list(reversed(selected))
            for name in order:
                worker = (
                    'from pathlib import Path\n'
                    'from dev.nosorozhek.scripts.run_benchmark import _run_case\n'
                    f'_run_case({name!r}, {round_number}, {args.trace!r}, '
                    f'Path({str(args.config.resolve())!r}), '
                    f'Path({str(output_root.resolve())!r}), '
                    f'Path({str(_checkpoint_path(name, args.trace).resolve())!r}), '
                    f'{args.case is not None and round_number == 1!r}, {options!r})'
                )
                subprocess.run([sys.executable, '-u', '-c', worker], check=True)
    except subprocess.CalledProcessError:
        _aggregate_checkpoints()
        raise

    if not args.trace:
        _aggregate_checkpoints()


if __name__ == '__main__':
    main()
