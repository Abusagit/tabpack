"""Scope active training, checkpoint and measurement hooks to one common.run call."""

import json
from contextlib import ExitStack, contextmanager
from functools import partial, partialmethod
from unittest.mock import patch

import tabpackage._training as training
from common import run
from dev.pepilica.scripts.epoch_windows import CandidateTracker, EpochWindows


def install_compact_checkpoints(patches, backend):
    """Scope the native training hooks to the active runner's ExitStack."""
    from tabpack_experimental.compact_checkpoints import (
        CompactCheckpoints,
        CompactTrainedTabPack,
    )

    compact = CompactCheckpoints(backend)
    original = training.rebuild_checkpoint_store

    def rebuild(store, new_checkpoints, *, required_keys, **options):
        native = original(
            store, new_checkpoints, required_keys=required_keys, **options
        )
        # Per epoch: best and latest. At finalization: best alone.
        best = new_checkpoints[0].keys.tolist()
        latest = new_checkpoints[1].keys.tolist() if len(new_checkpoints) > 1 else []
        compact.retain(backend, required_keys, best, latest)
        return native

    backend._save_hook.remove()
    backend.release_host_mirrors()
    patches.enter_context(patch.object(training, 'rebuild_checkpoint_store', rebuild))
    patches.enter_context(
        patch.object(
            training, 'TrainedTabPack', partial(CompactTrainedTabPack, compact=compact)
        )
    )
    return compact


@contextmanager
def runner_context(args, selected, optimizer_options):
    """Restore the runner and TabPack hooks even if setup or training raises."""
    backends = []
    stores = []
    tracker = CandidateTracker()
    original_factory, original_remove = (
        training.make_optimizer_pack,
        training.pack_remove,
    )
    original_native = run.VARIANTS['native']

    def record_hyperparameters(kwargs):
        tracker.initialize(kwargs)
        if args.out is not None:
            (args.out / 'sampled-hyperparameters.json').write_text(
                json.dumps(kwargs['per_model_hyperparameters'], indent=2) + '\n'
            )
        return kwargs

    with ExitStack() as patches:

        def remove_members(*values, pack_idx, **options):
            result = original_remove(*values, pack_idx=pack_idx, **options)
            tracker.remove(pack_idx)
            if backends:
                backends[-1].reclaim_inactive()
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
                patches.callback(obj.close)
                return obj

            patches.enter_context(patch.object(run.data, 'load', load))
            patches.enter_context(patch.object(run, 'Instrumenter', instrumenter))

        def native(kwargs):
            return original_native(record_hyperparameters(kwargs))

        def active(kwargs, *, grouped_first):
            if any(kwargs.get(key, False) for key in run.COMPILE_KEYS):
                raise ValueError(
                    'This comparison requires all torch.compile flags disabled'
                )
            from tabpack_experimental.tabpack_adapter import (
                ActiveTabPackBackend,
                move_training_pack,
            )

            hyperparameters = kwargs['per_model_hyperparameters']
            record_hyperparameters(kwargs)
            ids = tracker.ids

            # Limit the special device transfer to initial training construction.
            # Predictors constructed later must use the original TabPack.to.
            pack = training.tabpackage.nn.TabPack
            placement = patches.enter_context(ExitStack())
            placement.enter_context(
                patch.object(
                    pack,
                    'to',
                    partialmethod(
                        move_training_pack, grouped_first=grouped_first, move=pack.to
                    ),
                )
            )

            def make_optimizer(model, **options):
                placement.close()
                optimizer = original_factory(model, **options)
                backend = ActiveTabPackBackend(
                    model,
                    optimizer,
                    ids,
                    hyperparameters,
                    grouped_first=grouped_first,
                    compact_embeddings=selected.compact_embeddings,
                    direct_input=selected.direct_input,
                    grouped_head=selected.grouped_head,
                    cached_head_tiles=selected.cached_head_tiles,
                    reclaim_threshold=selected.reclaim_threshold,
                    rectangular_epilogue=selected.rectangular_epilogue,
                    square_epilogue=selected.square_epilogue,
                    **optimizer_options,
                )
                backends.append(backend)
                patches.callback(
                    backend.remove, discard=not selected.padded_checkpoints
                )
                if not selected.padded_checkpoints:
                    stores.append(install_compact_checkpoints(patches, backend))
                return optimizer

            patches.enter_context(
                patch.object(training, 'make_optimizer_pack', make_optimizer)
            )
            return kwargs

        patches.enter_context(patch.dict(run.VARIANTS, clear=True))
        run.VARIANTS.update(
            native=native,
            # Native first block/head; grouped square hidden matrices.
            active_square_matrices_only=partial(active, grouped_first=False),
            active_grouped_first=partial(active, grouped_first=True),
        )
        yield tracker, backends, stores
