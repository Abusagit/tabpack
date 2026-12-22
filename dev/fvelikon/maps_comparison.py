"""Generate and run matched, compiled Maps comparisons. See maps-investigation.md."""

import argparse
import gc
import json
import os
from pathlib import Path

from common import run, sweep

WORKLOADS = ('maps_routing', 'maps_routing_1024')
WIDE = ('maps_wide_1024', 'maps_wide_2048', 'maps_wide_3072', 'maps_wide_4096')


def configs(workload):
    if workload in WIDE:
        from dev.fvelikon.maps_wide import configs as wide_configs

        variants = dict(wide_configs(int(workload.split('_')[-1])))
        yield from variants.items()
        yield from tuned(variants['active'])
        return
    source = {name: cfg for _, name, _, cfg in sweep.jobs([workload])}
    for muon in ('padded', 'torch_gram', 'cublas_grouped', 'triton_gram'):
        for skip in (0, 1):
            name = f'native-{muon}-indexed-skip{skip}'
            yield name, source[name]
    for name in ('hidden-relu_dropout-native-padded', 'native-triton-indexed-skip0'):
        yield name, source[name]
    for algorithm in ('standard', 'gram'):
        for split in (1, 2, 4):
            which = f'active-relu_dropout-relu_dropout-{algorithm}-k{split}-t64'
            yield f'{algorithm}-k{split}', source[which]
    reference = source['active-relu_dropout-relu_dropout-gram-k2-t64']
    for tile, warps, epilogue, direct in (
        (64, 4, 'relu_dropout', True),
        (32, 4, 'relu_dropout', False),
        (64, 8, 'relu_dropout', False),
        (64, 8, 'relu_dropout', True),
        (64, 4, 'separate', False),
        (64, 8, 'separate', False),
        (128, 8, 'separate', False),
    ):
        name = f'gram-k2-b{tile}-w{warps}-{epilogue}-direct{int(direct)}'
        kernels = {
            **reference['kernels'],
            'backbone_tile': tile,
            'backbone_warps': warps,
            'direct_input': direct,
            'square_epilogue': epilogue,
            'rectangular_epilogue': epilogue,
        }
        yield name, {**reference, 'kernels': kernels}
    yield from tuned(reference)


def tuned(reference):
    for direct in (False, True):
        kernels = dict(
            reference['kernels'], backbone_autotune=True, direct_input=direct
        )
        yield 'tuned-direct' if direct else 'tuned', {**reference, 'kernels': kernels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workload', choices=WORKLOADS + WIDE, action='append')
    parser.add_argument('--capture-phase', choices=sweep.PHASES)
    parser.add_argument('--case', action='append')
    parser.add_argument('--compare-gather', action='store_true')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--mode', choices=('timing', 'nvtx', 'plan'), default='plan')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('rounds must be positive')
    if args.capture_phase and args.mode != 'nvtx':
        parser.error('Phase capture requires nvtx mode')
    queue = [
        (w, name, cfg)
        for w in args.workload or WORKLOADS
        for name, cfg in configs(w)
        if not args.case or name in args.case
    ]
    if not queue or set(args.case or []) - {c[1] for c in queue}:
        parser.error('Unknown case')
    if args.compare_gather:
        paired = []
        for w, name, cfg in queue:
            paired.append((w, name, cfg))
            kernels = {**cfg['kernels'], 'compile_gather': True}
            paired.append((w, name + '-gather', {**cfg, 'kernels': kernels}))
        queue = paired
    if args.mode == 'nvtx' and len(queue) != 1:
        parser.error('Profile one workload and case at a time')
    if args.mode == 'plan':
        print(json.dumps({f'{w}/{name}': cfg for w, name, cfg in queue}, indent=2))
        return
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    sweep.check_gpu(uuid, initial=True)
    import torch

    args.out.mkdir(exist_ok=True, parents=True)
    gpu = args.out / 'gpu.txt'
    if gpu.exists() and gpu.read_text() != uuid:
        raise SystemExit('Use the same GPU for all comparisons')
    gpu.write_text(uuid)
    for rep in range(args.rounds if args.mode == 'timing' else 1):
        for workload, name, cfg in queue if rep % 2 == 0 else reversed(queue):
            directory = args.out / args.mode / str(rep) / workload / name
            path = directory / 'status.json'
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['config'] != cfg or saved['gpu'] != uuid:
                    raise SystemExit(f'Settings changed for {path}')
                continue
            directory.mkdir(exist_ok=True, parents=True)
            print(rep, workload, name, flush=True)
            sweep.check_gpu(uuid)
            if args.mode == 'nvtx':
                inp = directory / 'input.json'
                inp.write_text(json.dumps(cfg))
                steps = 1 if args.capture_phase else 3
                run.main(
                    [
                        str(inp),
                        '--profile',
                        'nvtx',
                        '--epoch',
                        '1',
                        '--wait',
                        '7',
                        '--warmup',
                        '3',
                        '--steps',
                        str(steps),
                        '--num-steps',
                        str(10 + steps),
                        *(
                            ['--capture-phase', args.capture_phase]
                            if args.capture_phase
                            else []
                        ),
                        '--out',
                        str(directory),
                    ]
                )
                sweep.check_gpu(uuid)
                return
            result = sweep.measure(cfg, directory)
            sweep.check_gpu(uuid)
            dispatch = result['dispatch']
            if cfg['kernels'].get('backbone_autotune') and (
                not dispatch.get('autotune')
                or dispatch['fallbacks']
                or dispatch['active_calls'] != 20
            ):
                raise RuntimeError(
                    'Expected 20 active calls with measured GEMM choices'
                )
            result.update(
                gpu=uuid, config=cfg, workload=workload, case=name, repeat=rep
            )
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
