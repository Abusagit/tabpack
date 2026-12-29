"""Run ActiveFixedSlotMLP by default; delegate training/profiling to common.run."""

import argparse
import json
import sys
from pathlib import Path

from common import run
from dev.pepilica.scripts import DEFAULT_VARIANT
from dev.pepilica.scripts.active_integration import runner_context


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
    custom.add_argument('--padded-checkpoints', action='store_true')
    custom.add_argument('--reclaim-threshold', type=float)
    custom.add_argument('--compact-embeddings', action='store_true')
    custom.add_argument('--grouped-head', action='store_true')
    custom.add_argument('--cached-head-tiles', action='store_true')
    custom.add_argument('--direct-input', action=argparse.BooleanOptionalAction)
    custom.add_argument('--fully-fused', action='store_true')
    selected, common_argv = custom.parse_known_args(argv)
    if selected.cached_head_tiles and not selected.grouped_head:
        parser.error('--cached-head-tiles requires --grouped-head')
    if (
        selected.reclaim_threshold is not None
        and not 0 < selected.reclaim_threshold <= 1
    ):
        parser.error('--reclaim-threshold must be in (0, 1]')
    if selected.variant == 'native' and (
        selected.reclaim_threshold is not None or selected.padded_checkpoints
    ):
        parser.error('Storage options require an active variant')
    if (
        selected.compact_embeddings or selected.grouped_head
    ) and selected.variant != 'active_grouped_first':
        parser.error(
            'Compact embeddings and grouped head require --variant active_grouped_first'
        )
    if selected.direct_input and (
        selected.variant != 'active_grouped_first' or selected.compact_embeddings
    ):
        parser.error('--direct-input requires a grouped first layer without embeddings')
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
    with runner_context(args, selected, optimizer_options) as (
        tracker,
        backends,
        stores,
    ):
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
                'compact_embeddings': selected.compact_embeddings,
                'grouped_output_head': selected.grouped_head,
                'cached_head_tiles': selected.cached_head_tiles,
                'direct_input': any(b.direct_input for b in backends),
                'reclaim_threshold': selected.reclaim_threshold,
                'reclaimed_layers': sum(b.reclaims for b in backends),
                'host_mirrors': bool(backends) and not stores,
                'skip_inference_masks': bool(backends),
                'checkpoint_storage': 'compact' if stores else 'padded',
                'compact_checkpoint_bytes': sum(s.nbytes for s in stores),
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
                        'compact_embedding_calls': backend.embedding_calls,
                        'grouped_head_calls': backend.head_calls,
                        'direct_input_calls': backend.direct_input_calls,
                        'transfer_rebuilds': backend.rebuilds,
                    }
                    for backend in backends
                ],
            }
            (args.out / 'backend.json').write_text(
                json.dumps(metadata, indent=2) + '\n'
            )
        return report


if __name__ == '__main__':
    main()
