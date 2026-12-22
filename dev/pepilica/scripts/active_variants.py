"""Run ActiveFixedSlotMLP by default; delegate training/profiling to common.run."""

import argparse
import copy
import json
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import tabpackage._training as training
from common import run
from dev.pepilica.scripts import DEFAULT_VARIANT
from dev.pepilica.scripts.compile_options import validate_compile_options
from dev.pepilica.scripts.epoch_windows import CandidateTracker, EpochWindows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--mode', choices=('train', 'infer'), default='train')
    parser.add_argument('--layer-timings', action='store_true')
    parser.add_argument('--stop-after-profile', action='store_true')
    parser.add_argument('--measure-epochs', type=int, nargs='+')
    args, _ = parser.parse_known_args(argv)
    custom = argparse.ArgumentParser(add_help=False)
    custom.add_argument('--measure-epochs', type=int, nargs='+')
    custom.add_argument('--variant', default=DEFAULT_VARIANT)
    custom.add_argument(
        '--newton-schulz-algorithm', choices=('standard', 'gram'), default='standard'
    )
    custom.add_argument('--gram-split-k', type=int, choices=(1, 2, 4), default=1)
    custom.add_argument(
        '--first-optimizer-tile', type=int, choices=(32, 64), default=64
    )
    custom.add_argument(
        '--rectangular-epilogue', choices=('separate', 'relu', 'relu_dropout')
    )
    custom.add_argument(
        '--square-epilogue', choices=('separate', 'relu', 'relu_dropout')
    )
    custom.add_argument('--fully-fused', action='store_true')
    selected, common_argv = custom.parse_known_args(argv)
    if selected.fully_fused:
        if selected.variant != 'active_grouped_first':
            parser.error('--fully-fused requires --variant active_grouped_first')
        if any(
            mode not in (None, 'relu_dropout')
            for mode in (selected.rectangular_epilogue, selected.square_epilogue)
        ):
            parser.error('--fully-fused requires both epilogues to use relu_dropout')
    default_epilogue = 'relu_dropout' if selected.fully_fused else 'separate'
    selected.rectangular_epilogue = selected.rectangular_epilogue or default_epilogue
    selected.square_epilogue = selected.square_epilogue or default_epilogue
    common_argv.extend(['--variant', selected.variant])
    optimizer_options = {
        'first_optimizer_tile': selected.first_optimizer_tile,
        'newton_schulz_algorithm': selected.newton_schulz_algorithm,
        'gram_split_k': selected.gram_split_k,
    }
    if selected.variant != 'active_grouped_first' and (
        selected.first_optimizer_tile,
        selected.newton_schulz_algorithm,
        selected.gram_split_k,
    ) != (64, 'standard', 1):
        parser.error('First optimizer options require --variant active_grouped_first')
    if selected.variant != 'active_grouped_first' and (
        selected.rectangular_epilogue != 'separate'
    ):
        parser.error('--rectangular-epilogue requires --variant active_grouped_first')
    if selected.variant == 'native' and selected.square_epilogue != 'separate':
        parser.error('--square-epilogue requires an active variant')
    if args.mode == 'infer' and (selected.variant != 'native' or args.measure_epochs):
        parser.error('Inference requires --variant native and no --measure-epochs')
    if args.layer_timings and (selected.variant != 'native' or args.measure_epochs):
        parser.error('--layer-timings requires --variant native and no epoch windows')
    if args.measure_epochs and args.stop_after_profile:
        parser.error('--stop-after-profile cannot be combined with --measure-epochs')
    if args.measure_epochs and (
        min(args.measure_epochs) < 1
        or args.measure_epochs != sorted(set(args.measure_epochs))
    ):
        parser.error('--measure-epochs must be positive, strictly increasing epochs')
    backends = []
    tracker = CandidateTracker()
    windows = []
    original_factory, original_remove = (
        training.make_optimizer_pack,
        training.pack_remove,
    )
    original_variants = run.VARIANTS.copy()

    def record_hyperparameters(kwargs):
        tracker.initialize(kwargs)
        if args.out is not None:
            (args.out / 'sampled-hyperparameters.json').write_text(
                json.dumps(copy.deepcopy(kwargs['per_model_hyperparameters']), indent=2)
                + '\n'
            )
        return kwargs

    with ExitStack() as patches:

        def remove_members(*values, pack_idx, **options):
            tracker.remove(pack_idx)
            result = original_remove(*values, pack_idx=pack_idx, **options)
            return result

        patches.enter_context(patch.object(training, 'pack_remove', remove_members))
        if args.measure_epochs:
            original_load = run.data.load

            def load(cfg):
                arrays, meta = original_load(cfg)
                tracker.steps_per_epoch = (
                    len(arrays['train']['y']) + cfg['batch_size'] - 1
                ) // cfg['batch_size']
                return arrays, meta

            def instrumenter(mode, out, schedule, **options):
                steps = tracker.steps_per_epoch
                if schedule.start_step != (args.measure_epochs[0] - 1) * steps:
                    raise ValueError(
                        '--epoch must equal the first --measure-epochs entry'
                    )
                if schedule.total and schedule.total > steps:
                    raise ValueError(
                        'Each measurement window must fit inside its epoch'
                    )
                obj = EpochWindows(
                    mode,
                    out,
                    schedule,
                    epochs=args.measure_epochs,
                    steps_per_epoch=steps,
                    tracker=tracker,
                    **options,
                )
                windows.append(obj)
                return obj

            patches.enter_context(patch.object(run.data, 'load', load))
            patches.enter_context(patch.object(run, 'Instrumenter', instrumenter))

        def native(kwargs):
            return original_variants['native'](record_hyperparameters(kwargs))

        def active(kwargs, *, grouped_first):
            validate_compile_options(
                selected.variant,
                kwargs,
                has_embeddings=bool(kwargs['model'].get('numerical_embeddings')),
                grouped_muon=kwargs['optimizer'].get('muon_backend') == 'grouped',
            )
            from tabpack_experimental.tabpack_adapter import ActiveTabPackBackend

            hyperparameters = kwargs['per_model_hyperparameters']
            record_hyperparameters(kwargs)
            ids = tracker.ids

            def make_optimizer(model, **options):
                optimizer = original_factory(model, **options)
                backends.append(
                    ActiveTabPackBackend(
                        model,
                        optimizer,
                        ids,
                        hyperparameters,
                        grouped_first=grouped_first,
                        rectangular_epilogue=selected.rectangular_epilogue,
                        square_epilogue=selected.square_epilogue,
                        **optimizer_options,
                    )
                )
                return optimizer

            patches.enter_context(
                patch.object(training, 'make_optimizer_pack', make_optimizer)
            )
            return kwargs

        run.VARIANTS.clear()
        run.VARIANTS.update(
            native=native,
            # Native first block/head; grouped square hidden matrices.
            active_square_matrices_only=partial(active, grouped_first=False),
            active_grouped_first=partial(active, grouped_first=True),
        )
        try:
            report = run.main(common_argv)
            if args.out is not None:
                compile_flags = {
                    key: bool(report['config'].get(key)) for key in run.COMPILE_KEYS
                }
                metadata = {
                    'runner': 'common.run',
                    'layout': 'active-only activations; fixed parameter slots'
                    if backends
                    else 'native padded TabPack',
                    'grouped_first': selected.variant == 'active_grouped_first',
                    'grouped_output_head': False,
                    'rectangular_epilogue': selected.rectangular_epilogue
                    if selected.variant == 'active_grouped_first'
                    else None,
                    'square_epilogue': selected.square_epilogue if backends else None,
                    'first_layer_optimizer': optimizer_options
                    if selected.variant == 'active_grouped_first'
                    else None,
                    'hidden_tiles': [64, 64] if backends else None,
                    'torch_compile': any(compile_flags.values()),
                    'compile_flags': compile_flags,
                    'cuda_graph_replay': False,
                    'routing_changes': tracker.routes,
                    'remaining_candidates': tracker.snapshot(),
                    'backends': [
                        {
                            'type': type(backend).__name__,
                            'remaining_ids': backend.ids.copy(),
                            'widths': backend.widths,
                            'hidden_depths': backend.depths,
                            'forward_calls': backend.calls,
                            'fallback_calls': backend.fallback_calls,
                            'transfer_rebuilds': backend.rebuilds,
                        }
                        for backend in backends
                    ],
                }
                (args.out / 'backend.json').write_text(
                    json.dumps(metadata, indent=2) + '\n'
                )
            return report
        finally:
            for window in windows:
                window.close()
            for backend in reversed(backends):
                backend.remove()
            run.VARIANTS.clear()
            run.VARIANTS.update(original_variants)


if __name__ == '__main__':
    main()
