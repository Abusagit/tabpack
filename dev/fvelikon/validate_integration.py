"""Evaluate compiled backend choices through removal, checkpoints and convergence."""

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import torch

import tabpackage
import tabpackage._instrument
from common import data, run, sweep
from common.profiling import Instrumenter, Schedule


class EpochTimings(Instrumenter):
    """Track first-step and warmed training time after each membership change."""

    def __init__(self, folder):
        super().__init__('timing', folder, Schedule(0, 10, 7, 3))
        self.track_compilation = True
        self.epochs = []
        self.events = []

    def phase(self, name):
        ctx = super().phase(name)
        if name == 'gather' and not self.events:
            self.events.append(torch.cuda.Event(enable_timing=True))
            self.events[-1].record()
            self.initial_graphs, self.initial_breaks = self._compile_counts()
        return ctx

    def step_end(self):
        if len(self.events) <= 20:
            self.events.append(torch.cuda.Event(enable_timing=True))
            self.events[-1].record()
        if len(self.events) == 21 and not hasattr(self, 'compilation'):
            graphs, breaks = self._compile_counts()
            self.compilation = {
                'graphs': graphs - self.initial_graphs,
                'breaks': breaks - self.initial_breaks,
            }
        super().step_end()

    def epoch_end(self):
        super().epoch_end()
        if len(self.events) != 21:
            raise RuntimeError('Expected at least 20 steps per epoch')
        self.events[-1].synchronize()
        self.epochs.append(
            {
                'first_ms': self.events[0].elapsed_time(self.events[1]),
                'steps_11_20_ms_per_step': self.events[10].elapsed_time(self.events[20])
                / 10,
                **self.compilation,
            }
        )
        self.events.clear()
        del self.compilation


def variants(workload, selected=None):
    rows = {name: cfg for _, name, _, cfg in sweep.comparison_jobs([workload])}
    native = rows['padded-native']
    yield 'native', native
    yield 'tuned', rows['active_grouped_first-tuned']
    if selected:
        candidate = json.loads((selected / f'{workload}.json').read_text())
        if candidate not in rows.values():
            raise ValueError(f'Unmatched selected workload {workload}')
        if candidate not in (native, rows['active_grouped_first-tuned']):
            yield 'selected', candidate


@torch.inference_mode()
def evaluate(trained, arrays, cfg, metric):
    def make_predictor():
        return (
            trained.make_predictor(
                ensemble_names=['greedy'], autocast_dtype=run.autocast_dtype(cfg)
            )
            .cuda()
            .eval()
        )

    predictor = make_predictor()
    stream = io.BytesIO()
    torch.save(predictor.state_dict(), stream)
    stream.seek(0)
    restored = make_predictor()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    batch = cfg['inference_batch_size']
    predictions = []
    for i in range(0, len(arrays['y']), batch):
        args = [
            torch.as_tensor(arrays[k][i : i + batch], device='cuda')
            if k in arrays
            else None
            for k in ('x_num', 'x_cat')
        ]
        output = restored(*args)[1]['greedy']
        if not i:
            torch.testing.assert_close(
                output, predictor(*args)[1]['greedy'], rtol=0, atol=0
            )
        predictions.append(output.cpu())
    return float(
        metric(y_true=torch.as_tensor(arrays['y']), y_pred=torch.cat(predictions))
    )


def train(cfg, folder, shrinking, uuid, recompile_limit):
    run.setup_torch(cfg)
    arrays, meta = data.load(cfg)
    datasets = {
        s: {k: torch.as_tensor(v, device='cuda') for k, v in arrays[s].items()}
        for s in ('train', 'val')
    }
    kwargs = run.build_train_kwargs(
        cfg, meta, datasets, None if shrinking else cfg['max_epochs']
    )
    if shrinking:
        for i, h in enumerate(kwargs['per_model_hyperparameters']):
            h['max_epochs'] = 1 + i % 3
    if not kwargs['compile_model']:
        raise ValueError('Expected compiled model')
    inst = EpochTimings(folder)
    previous = tabpackage._instrument.get_instrumenter()
    tabpackage._instrument.set_instrumenter(inst)
    try:
        sweep.check_gpu(uuid)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        # A failed compile must not silently become an eager timing result.
        with (
            torch._dynamo.config.patch(
                fail_on_recompile_limit_hit=True, recompile_limit=recompile_limit
            )
            if cfg['kernels'].get('dynamic_pack')
            else contextlib.nullcontext()
        ):
            trained = tabpackage.train(**kwargs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_mib = torch.cuda.max_memory_allocated() / 2**20
    finally:
        tabpackage._instrument.set_instrumenter(previous)
        inst.close()
    profile = inst.summary()
    history = trained.load_model_history()
    ids = [row['ids'].tolist() for row in history]
    if shrinking:
        expected = [[i for i in range(cfg['n_models']) if i % 3 >= j] for j in range(3)]
        if ids != expected:
            raise RuntimeError(f'Unexpected surviving IDs {ids}')
    _, metric, _, name = run.make_task(meta)
    val = float(trained.load_ensemble_metrics('greedy')['val'][name])
    test = evaluate(trained, arrays['test'], cfg, metric)
    if not (math.isfinite(val) and math.isfinite(test)):
        raise ValueError('Non-finite ensemble metric')
    dispatch = profile['kernel_dispatch']
    if dispatch.get('fallbacks', 0):
        raise RuntimeError('Unexpected native fallback')
    return {
        'config': cfg,
        'recompile_limit': recompile_limit,
        'gpu': uuid,
        'environment': run.environment(),
        'data_hashes': {
            s: {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in a.items()}
            for s, a in arrays.items()
        },
        'members': kwargs['per_model_hyperparameters'],
        'active_ids': ids,
        'epoch_timings': inst.epochs,
        'train_peak_mib': peak_mib,
        'train_steps': trained.get_training_loop_step(),
        'train_s': elapsed,
        'metric': name,
        'val': val,
        'test': test,
        'validation_curve': [
            {
                'step': r['training_loop_step'],
                'elapsed_s': r['time'],
                'value': float(r['metrics']['val'][name]),
            }
            for r in trained.load_ensemble_history('greedy')
        ],
        'predictor_roundtrip': True,
        'profile': profile,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--selected', type=Path)
    parser.add_argument('--workload', choices=sweep.WORKLOADS, action='append')
    parser.add_argument('--shrinking', action='store_true')
    parser.add_argument('--compile-gather', action='store_true')
    parser.add_argument('--dynamic-pack', action='store_true')
    parser.add_argument('--recompile-limit', type=int)
    args = parser.parse_args()
    if args.recompile_limit is not None and (
        not args.dynamic_pack or args.recompile_limit < 1
    ):
        parser.error('Use a positive --recompile-limit with --dynamic-pack')
    if args.dynamic_pack and args.recompile_limit is None:
        args.recompile_limit = torch._dynamo.config.recompile_limit
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    sweep.check_gpu(uuid, initial=True)
    for workload in args.workload or sweep.WORKLOADS:
        ref = None
        for label, cfg in variants(workload, args.selected):
            if args.compile_gather:
                cfg = {**cfg, 'kernels': {**cfg['kernels'], 'compile_gather': True}}
            if args.dynamic_pack:
                cfg = {**cfg, 'kernels': {**cfg['kernels'], 'dynamic_pack': True}}
            sweep.check_gpu(uuid)
            folder = (
                args.out / ('shrink' if args.shrinking else 'full') / workload / label
            )
            folder.mkdir(parents=True, exist_ok=True)
            result = folder / 'result.json'
            if result.exists():
                row = json.loads(result.read_text())
                if (row['config'], row['gpu'], row.get('recompile_limit')) != (
                    cfg,
                    uuid,
                    args.recompile_limit,
                ):
                    raise ValueError(f'Inconsistent run {folder}')
            else:
                print('Starting', folder, flush=True)
                row = train(cfg, folder, args.shrinking, uuid, args.recompile_limit)
                sweep.check_gpu(uuid)
                tmp = result.with_suffix('.tmp')
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(result)
            inputs = (row['data_hashes'], row['members'])
            if ref is not None and inputs != ref:
                raise ValueError('Mismatched paired run')
            ref = inputs
            print(
                'Finished',
                folder,
                row['metric'],
                row['val'],
                row['test'],
                row['train_s'],
                flush=True,
            )
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
