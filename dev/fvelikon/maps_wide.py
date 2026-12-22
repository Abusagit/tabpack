"""Compiled, paired width sweep on Maps with stable member assignments."""

import argparse
import gc
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from common import run, sweep
from common.kernel_matrix import BASELINE

WIDTHS = (2048, 4096, 3072, 1024)
ACTIVE = 'active-relu_dropout-relu_dropout-gram-k2-t64'
VARIANTS = {'native': BASELINE, 'active': ACTIVE, 'skip': 'native-padded-indexed-skip1'}


def configs(width):
    sources = {case: cfg for _, case, _, cfg in sweep.jobs(['maps_routing_1024'])}
    for variant, case in VARIANTS.items():
        base = sources[case]
        # The duplicated 1024 in the control preserves the same eight-way draw.
        yield (
            variant,
            {**base, 'widths': [*base['widths'], width], 'name': f'maps_wide_{width}'},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--width', type=int, choices=WIDTHS, action='append')
    parser.add_argument('--variant', choices=VARIANTS, action='append')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    jobs = [
        (w, name, cfg)
        for w in args.width or WIDTHS
        for name, cfg in configs(w)
        if not args.variant or name in args.variant
    ]
    if args.plan:
        for w, name, cfg in jobs:
            draws = run.sample_hyperparameters(cfg)
            print(w, name, [p['model']['d_block'] for p in draws])
        return
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    sweep.check_gpu(uuid, initial=True)
    import torch

    args.out.mkdir(exist_ok=True, parents=True)
    gpu = args.out / 'gpu.txt'
    if gpu.exists() and gpu.read_text() != uuid:
        raise SystemExit('GPU mismatch')
    gpu.write_text(uuid)
    for rep in range(args.rounds):
        for width, name, cfg in jobs if rep % 2 == 0 else reversed(jobs):
            directory = args.out / str(rep) / str(width) / name
            path = directory / 'status.json'
            if path.exists():
                prev = json.loads(path.read_text())
                if prev['config'] != cfg or prev['gpu'] != uuid:
                    raise SystemExit(f'Settings changed at {path}')
                if prev['status'] == 'ok':
                    continue
            if shutil.disk_usage(args.out).free < 5 * 2**30:
                raise SystemExit('Low disk space')
            directory.mkdir(parents=True, exist_ok=True)
            sweep.check_gpu(uuid)
            print('Starting', rep, width, name, flush=True)
            start = time.monotonic()
            try:
                result = sweep.measure(cfg, directory)
                report = json.loads((directory / 'report.json').read_text())
                result['sparsity'] = report['train_profile']['backbone_sparsity'][0]
                if name == 'active' and (
                    result['dispatch']['active_calls'] != 20
                    or result['dispatch']['fallbacks']
                ):
                    raise RuntimeError('Unexpected active dispatch')
                del report
            except Exception as exc:  # noqa: BLE001 - retain failures including OOM
                (directory / 'exception.txt').write_text(traceback.format_exc())
                result = {'status': 'error', 'error': repr(exc)[:700]}
            sweep.check_gpu(uuid)
            result.update(
                width=width,
                variant=name,
                repeat=rep,
                gpu=uuid,
                config=cfg,
                elapsed=time.monotonic() - start,
            )
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result) + '\n')
            tmp.replace(path)
            print(
                'Finished',
                rep,
                width,
                name,
                result.get('step_ms', result.get('error')),
                result.get('peak_mib'),
                flush=True,
            )
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
