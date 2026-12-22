"""Enumerate TabPack integration experiments. Does not launch training."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

LINEARS = ('native', 'triton', 'coo_row', 'coo_z', 'coo_hilbert')
MUON = {
    'padded': {'muon': 'padded'},
    'torch_gram': {'muon': 'torch', 'newton_schulz': 'auto_gram'},
    'triton': {'muon': 'triton'},
    'triton_standard_replay': {'muon': 'triton', 'ns_cuda_graph': True},
    'triton_gram': {'muon': 'triton', 'newton_schulz': 'auto_gram'},
    'triton_replay': {
        'muon': 'triton',
        'newton_schulz': 'auto_gram',
        'gram_cuda_graph': True,
    },
    'triton_auto_replay': {
        'muon': 'triton',
        'newton_schulz': 'auto_gram',
        'ns_cuda_graph': True,
    },
    **{
        f'cublas_{bx}': {'muon': 'cublas', 'cublas_bx': bx}
        for bx in ('auto', 'grouped', 'lt')
    },
}
EPILOGUES = ('separate', 'relu', 'relu_dropout')
WORKLOADS = (
    'california',
    'california_1024',
    'homecredit',
    'homecredit_1024',
    'maps_routing',
    'maps_routing_1024',
    'synthetic_small',
    'synthetic_hetero_1024',
)
COMPILE = {
    'eager': (),
    'whole': ('compile_model',),
    'first': ('compile_model_first_block',),
    'emb': ('compile_model_numerical_embeddings',),
    'emb_first': ('compile_model_numerical_embeddings', 'compile_model_first_block'),
}


def legacy_cases():
    """Yield family, case, applicability, proposed override, existing active CLI."""
    for linear, muon, forward, skip in product(
        LINEARS, MUON, ('indexed', 'dense'), (False, True)
    ):
        case = f'{linear}-{muon}-{forward}-skip{int(skip)}'
        base = {
            'kernels': {'layout': 'padded', 'linear': linear, **MUON[muon]},
            'forward_impl': forward,
            'muon_skip_zero_updates': skip,
        }
        yield 'padded', case, 'all', base, ''
        for mode, keys in COMPILE.items():
            for compile_ns in (False, True) if muon == 'padded' else (False,):
                if not keys and not compile_ns:
                    continue
                overrides = {**base, **dict.fromkeys(keys, True)}
                if compile_ns:
                    overrides['compile_optimizer_muon_newton_schulz'] = True
                name = f'{case}-{mode}-ns{int(compile_ns)}'
                scope = 'embeddings' if mode.startswith('emb') else 'all'
                yield 'compile', name, scope, overrides, ''

    for square, linear, muon in product(EPILOGUES, LINEARS, MUON):
        kernels = {
            'layout': 'active_hidden',
            'square_epilogue': square,
            'first': {'linear': linear, **MUON[muon]},
        }
        cli = ''
        if (linear, muon) == ('native', 'padded'):
            cli = f'--variant active_square_matrices_only --square-epilogue {square}'
        name = f'hidden-{square}-{linear}-{muon}'
        yield (
            'active_hidden' if cli else 'hybrid',
            name,
            'all',
            {'kernels': kernels},
            cli,
        )
        if cli:
            for mode in ('eager', 'first', 'emb', 'emb_first'):
                for ns in (False, True):
                    if mode == 'eager' and not ns:
                        continue
                    settings = {
                        'kernels': kernels,
                        **dict.fromkeys(COMPILE[mode], True),
                    }
                    if ns:
                        settings['compile_optimizer_muon_newton_schulz'] = True
                    scope = 'embeddings' if mode.startswith('emb') else 'all'
                    yield (
                        'active_compile',
                        f'{name}-{mode}-ns{int(ns)}',
                        scope,
                        settings,
                        cli,
                    )

    for rect, square, algorithm, split, tile in product(
        EPILOGUES, EPILOGUES, ('standard', 'gram'), (1, 2, 4), (32, 64)
    ):
        kernels = {
            'layout': 'active_grouped_first',
            'rectangular_epilogue': rect,
            'square_epilogue': square,
            'newton_schulz_algorithm': algorithm,
            'gram_split_k': split,
            'first_optimizer_tile': tile,
        }
        name = f'active-{rect}-{square}-{algorithm}-k{split}-t{tile}'
        cli = (
            f'--variant active_grouped_first --rectangular-epilogue {rect} '
            f'--square-epilogue {square} --newton-schulz-algorithm {algorithm} '
            f'--gram-split-k {split} --first-optimizer-tile {tile}'
        )
        yield 'active_grouped_first', name, 'all', {'kernels': kernels}, cli
        yield (
            'active_compile',
            f'{name}-emb',
            'embeddings',
            {'kernels': kernels, 'compile_model_numerical_embeddings': True},
            cli,
        )


BASELINE = 'native-padded-indexed-skip0'


def cases():
    """One compiled model per distinct kernel configuration on each workload."""
    for family, name, scope, overrides, _ in legacy_cases():
        if family in ('compile', 'active_compile'):
            continue
        kernels = overrides['kernels']
        torch_ns = kernels['layout'] != 'active_grouped_first' and kernels.get(
            'first', kernels
        )['muon'] in ('padded', 'torch')
        yield (
            family,
            name,
            scope,
            {
                **overrides,
                'compile_model': True,
                'compile_optimizer_muon_newton_schulz': torch_ns,
            },
            '',
        )


def comparison_cases(base):
    """Matched compiled runs, varying one backend at a time."""
    variants = [
        (BASELINE, 'native'),
        ('active-relu_dropout-relu_dropout-gram-k2-t64', 'tuned'),
        ('native-padded-indexed-skip1', 'skip'),
        ('native-padded-dense-skip0', 'dense'),
        ('hidden-relu_dropout-native-padded', 'hidden-tuned'),
        ('active-relu_dropout-relu_dropout-standard-k1-t64', 'standard-tuned'),
        ('active-relu_dropout-relu_dropout-gram-k2-t64', 'active'),
        *(
            (f'native-{name}-indexed-skip0', name)
            for name in (
                'cublas_auto',
                'cublas_grouped',
                'cublas_lt',
                'torch_gram',
                'triton',
                'triton_standard_replay',
                'triton_gram',
                'triton_replay',
                'triton_auto_replay',
            )
        ),
        *(
            (f'{name}-padded-indexed-skip0', name)
            for name in ('triton', 'coo_row', 'coo_z', 'coo_hilbert')
        ),
    ]
    configs = {name: (family, overrides) for family, name, _, overrides, _ in cases()}
    for source, label in variants:
        family, overrides = configs[source]
        if label.endswith('tuned'):
            kernels = {**overrides['kernels'], 'backbone_autotune': True}
            if family == 'active_grouped_first' and not base.get('embedding_dims'):
                kernels['direct_input'] = True
            overrides = {**overrides, 'kernels': kernels}
        name = f'{family}-{label}' if label != 'triton' else source
        yield family, name, 'all', overrides, ''


def pilot(family, settings):
    """Measure isolated changes before sampling interactions."""
    k = settings['kernels']
    if family == 'padded':
        if settings['forward_impl'] != 'indexed' or settings['muon_skip_zero_updates']:
            return False
        if k['linear'] == 'native' or k['muon'] == 'padded':
            return True
        return k['linear'] == 'triton' and (
            k['muon'] == 'triton' or k.get('cublas_bx') == 'auto'
        )
    if family == 'active_grouped_first':
        default = (
            k['newton_schulz_algorithm'] == 'standard'
            and k['gram_split_k'] == 1
            and k['first_optimizer_tile'] == 64
        )
        return (
            default
            or k['rectangular_epilogue'] == k['square_epilogue'] == 'relu_dropout'
        )
    return family == 'active_hidden'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workload', choices=WORKLOADS)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / 'configs'
    workloads = {
        name: json.loads((root / f'{name}.json').read_text())
        for name in WORKLOADS
        if not args.workload or args.workload == name
    }
    with args.out.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(
            ['family', 'case', 'pilot', 'workloads', 'proposed_settings', 'active_cli']
        )
        for family, name, scope, overrides, cli in cases():
            initial = pilot(family, overrides)
            if args.pilot and not initial:
                continue
            names = [
                key
                for key, cfg in workloads.items()
                if scope == 'all' or cfg.get('embedding_dims')
            ]
            if names:
                writer.writerow(
                    [
                        family,
                        name,
                        int(initial),
                        ' '.join(names),
                        json.dumps(overrides, separators=(',', ':'), sort_keys=True),
                        cli,
                    ]
                )


if __name__ == '__main__':
    main()
