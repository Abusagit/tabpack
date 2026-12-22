"""Compile Maps BF16 kernels for SM90 offline and inspect CUDA resource usage."""

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from tabpackage._kernels.active import active_fixed_slot as slot
from tabpackage._kernels.active.autotune import CANDIDATES
from tabpackage._kernels.active.fixed_slot_matrix import RectangularFixedSlotPlan
from tabpackage._kernels.active.grouped_gemm import grouped_dot


def compile_kernel(func, types, constants, warps):
    if func is grouped_dot:
        types = [*types, 'constexpr']
        constants = {'LAYOUT': None, **constants}
    signature = dict(zip(func.arg_names, types, strict=True))
    attrs = {
        (i,): [['tt.divisibility', 16]]
        for i, t in enumerate(types)
        if t.startswith('*')
    }
    src = ASTSource(func, signature=signature, constexprs=constants, attrs=attrs)
    result = triton.compile(
        src, target=GPUTarget('cuda', 90, 32), options={'num_warps': warps}
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'kernel.cubin'
        path.write_bytes(result.asm['cubin'])
        info = subprocess.check_output(
            ['cuobjdump', '--dump-resource-usage', str(path)], text=True
        )
        sass = subprocess.check_output(
            ['cuobjdump', '--dump-sass', str(path)], text=True
        )
    stats = dict(re.findall(r'(\w+):\s*(\d+)', info))
    return [
        stats['REG'],
        stats['STACK'],
        stats['LOCAL'],
        result.metadata.shared,
        len(re.findall(r'\b(?:STL|LDL)\b', sass)),
        len(re.findall(r'\b(?:HGMMA|HMMA)\b', sass)),
        len(re.findall(r'\bLDG\.', sass)),
        len(re.findall(r'\bLDGSTS\.', sass)),
        len(re.findall(r'\bLDG(?:STS)?\.[^ ]*128\b', sass)),
    ]


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Run offline with CUDA_VISIBLE_DEVICES=""')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tuning', action='store_true')
    tuning = parser.parse_args().tuning
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            'kernel',
            'tile',
            'warps',
            'registers',
            'stack_bytes',
            'local_bytes',
            'shared_bytes',
            'local_load_store_instructions',
            'mma_instructions',
            'global_loads',
            'async_copies',
            'loads_128bit',
        ]
    )
    from common.run import sample_hyperparameters
    from dev.fvelikon.maps_wide import configs

    draws = sample_hyperparameters(dict(configs(4096))['active'])
    widths = [h['model']['d_block'] for h in draws]
    participants = [i for i, h in enumerate(draws) if h['model']['n_blocks'] > 1]
    first = RectangularFixedSlotPlan(
        [(w, 1002) for w in widths], 1024, device='cpu', specialize=True
    )
    hidden = RectangularFixedSlotPlan(
        widths, 1024, device='cpu', specialize=True, participating=participants
    )
    shapes = (
        CANDIDATES
        if tuning
        else [
            (size, size, warps)
            for size, warps in ((32, 4), (64, 4), (64, 8), (128, 4), (128, 8))
        ]
    )
    for bm, bn, warps in shapes:
        tile = f'{bm}x{bn}' if tuning else bm
        ct = 'constexpr'
        bf = '*bf16'
        fp = '*fp32'
        task = ['*i64', '*i32']
        mask = ['*i1', fp, '*i64']
        mm = ['i32', ct, ct, ct, ct]
        tile_opts = {'BM': bm, 'BN': bn, 'BK': 32}
        for name, fn, sig, opts in [
            (
                'hidden_forward',
                slot.active_slot_mm,
                [bf, fp, fp, bf, *task, *mm, *mask],
                {'BATCH': 1024},
            ),
            (
                'hidden_dx',
                slot.active_slot_dx,
                [bf, fp, bf, *task, *mm],
                {'BATCH': 1024},
            ),
            (
                'hidden_dw',
                slot.active_slot_dw,
                [bf, bf, fp, *task, *mm],
                {'BATCH': 1024},
            ),
            (
                'first_forward',
                grouped_dot,
                [bf, bf, fp, bf, *task, *([ct] * 8), *mask],
                {
                    'BIAS': True,
                    'Addend': None,
                    'ALPHA': 1.0,
                    'BETA': 0.0,
                    'ROUND_OUTPUT': False,
                },
            ),
            (
                'first_dw',
                grouped_dot,
                [bf, bf, ct, bf, *task, *([ct] * 11)],
                {
                    'Bias': None,
                    'BIAS': False,
                    'Addend': None,
                    'ALPHA': 1.0,
                    'BETA': 0.0,
                    'ROUND_OUTPUT': True,
                    'ReluMask': None,
                    'Keep': None,
                    'Seed': None,
                },
            ),
        ]:
            kernel_opts = {**tile_opts, **opts}
            if bm == bn:
                writer.writerow(
                    [name, tile, warps, *compile_kernel(fn, sig, kernel_opts, warps)]
                )
                if name.endswith('_forward'):
                    flags = dict.fromkeys(fn.arg_names[-3:], None)
                    writer.writerow(
                        [
                            name + '_separate',
                            tile,
                            warps,
                            *compile_kernel(
                                fn, sig[:-3] + [ct] * 3, {**kernel_opts, **flags}, warps
                            ),
                        ]
                    )
            if not tuning:
                continue
            plan = first if name.startswith('first') else hidden
            forward = name.endswith('_forward')
            dw = name.endswith('_dw')
            op = (
                plan.forward if forward else plan.weight_grad if dw else plan.input_grad
            )
            btype = fp if not dw and plan is hidden else bf
            outtype = fp if dw and plan is hidden else bf
            spec = [
                bf,
                btype,
                fp if forward else ct,
                outtype,
                *task,
                *([ct] * 8),
                *(mask if forward else [ct] * 3),
            ]
            constants = dict(
                tile_opts,
                LAYOUT=op.layout,
                BIAS=forward,
                Addend=None,
                ALPHA=1.0,
                BETA=0.0,
                ROUND_OUTPUT=dw,
            )
            if not forward:
                constants.update(Bias=None, ReluMask=None, Keep=None, Seed=None)
            writer.writerow(
                [
                    name + '_specialized',
                    tile,
                    warps,
                    *compile_kernel(grouped_dot, spec, constants, warps),
                ]
            )
            sys.stdout.flush()


if __name__ == '__main__':
    main()
