"""Measure standalone gather and backward kernels on the original Maps draw."""

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

from common import data, run, sweep
from tabpackage._kernels.active.active_fixed_slot import active_slot_db
from tabpackage._kernels.active.fixed_slot_matrix import _bias_gradient
from tabpackage._kernels.active.grouped_mlp_block import (
    _GRAD_ZERO_BLOCK,
    GroupedMLPBlock,
    _zero_unwritten_gradients,
)
from tabpackage._training import make_shuffled_batch_indices_pack


@triton.jit
def _gather_rows(
    X, Ids, Y, STRIDE, BATCH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    dest = tl.program_id(0)
    src = tl.load(Ids + (dest // BATCH) * STRIDE + dest % BATCH)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    data = tl.load(X + src * WIDTH + cols, valid, 0)
    tl.store(Y + dest.to(tl.int64) * WIDTH + cols, data, valid)


def measure(fn):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(9):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10)
    return statistics.median(samples)


def gather(cfg, arrays):
    batch = cfg['batch_size']
    x = tuple(torch.as_tensor(v, device='cuda') for v in arrays['train'].values())
    ids = make_shuffled_batch_indices_pack(
        total_size=len(x[0]), batch_size=batch, pack_size=cfg['n_models'], device='cuda'
    )

    def advanced(idx):
        return tuple(v[idx] for v in x)

    def selected(idx):
        rows = idx.reshape(-1)
        return tuple(v.index_select(0, rows).view(*idx.shape, *v.shape[1:]) for v in x)

    def rowwise(idx):
        # Training indices are produced by argsort, with an epoch-sized stride.
        output = []
        for v in x:
            if v.ndim == 2 and v.shape[1] >= 128 and v.is_contiguous():
                assert idx.stride(1) == 1
                y = v.new_empty((*idx.shape, v.shape[1]))
                _gather_rows[(idx.numel(),)](
                    v,
                    idx,
                    y,
                    idx.stride(0),
                    idx.shape[1],
                    v.shape[1],
                    triton.next_power_of_2(v.shape[1]),
                )
                output.append(y)
            else:
                output.append(v[idx])
        return tuple(output)

    for name, fn in [
        ('advanced', advanced),
        ('index_select', selected),
        ('rowwise', rowwise),
        ('compiled_advanced', torch.compile(advanced, fullgraph=True)),
        ('compiled_index_select', torch.compile(selected, fullgraph=True)),
    ]:
        for j in (0, -1):
            torch.testing.assert_close(fn(ids[j]), advanced(ids[j]), rtol=0, atol=0)
        batches = iter(ids[:-1] * 100)
        yield (
            'gather',
            0,
            name,
            measure(lambda fn=fn, batches=batches: fn(next(batches))),
        )


def backward(cfg, input_width):
    models = [x['model'] for x in run.sample_hyperparameters(cfg)]
    widths = [x['d_block'] for x in models]
    batch = cfg['batch_size']
    ids = tuple(range(len(widths)))
    for layer in range(max(x['n_blocks'] for x in models)):
        active = tuple(i for i in ids if models[i]['n_blocks'] > layer)
        block = GroupedMLPBlock(
            widths if layer else [input_width] * len(ids), widths, device='cuda'
        )
        plan = block.prepare(batch, ids, active)
        dz = torch.randint(
            -2, 3, (batch, sum(widths)), device='cuda', dtype=torch.bfloat16
        )
        mask = plan.mask.bool()
        dz[:, ~mask] = 0
        db = torch.zeros_like(block.bias)

        def bias(plan=plan, dz=dz, db=db):
            plan.gemm.backward(dz, None, None, None, None, db)

        bias()
        expected = dz.float().sum(0).bfloat16().float()
        torch.testing.assert_close(db, expected, rtol=0, atol=0)
        yield 'bias', layer, 'grouped', measure(bias)
        p = plan.gemm.plan
        for rows, warps in ((32, 1), (64, 2), (128, 8), (256, 8)):

            def tiled(p=p, rows=rows, warps=warps, db=db, dz=dz, square=block.square):
                grid = (len(p.bias_tasks),)
                if square:
                    active_slot_db[grid](
                        dz,
                        db,
                        p.descriptors,
                        p.bias_tasks,
                        p.stride,
                        p.batch,
                        rows,
                        32,
                        num_warps=warps,
                    )
                else:
                    _bias_gradient[grid](
                        dz,
                        db,
                        p.forward.descriptors,
                        p.bias_tasks,
                        rows,
                        32,
                        num_warps=warps,
                    )

            db[mask] = float('nan')
            tiled()
            torch.testing.assert_close(db, expected, rtol=0, atol=0)
            yield 'bias', layer, f'rows{rows}_w{warps}', measure(tiled)
        # Equivalent only when all slots are present in order and unused dz is zero.
        yield 'bias', layer, 'sum', measure(lambda db=db, dz=dz: db.copy_(dz.sum(0)))
        tasks = plan.gradient_zero_tasks
        if tasks is not None:
            dw = torch.ones_like(block.weight)
            db.fill_(1)

            def zero(dw=dw, db=db, tasks=tasks):
                _zero_unwritten_gradients[(len(tasks),)](
                    dw, db, tasks, _GRAD_ZERO_BLOCK
                )

            zero()
            for i, chunk in enumerate(dw.split([w * w for w in widths])):
                assert (chunk == (1 if i in active else 0)).all()
            torch.testing.assert_close(db, mask.float(), atol=0, rtol=0)
            yield 'zero', layer, 'unwritten', measure(zero)
            # This would have to execute before dW/db, never after them.
            yield (
                'zero',
                layer,
                'full_before_gemm',
                measure(lambda dw=dw, db=db: (dw.zero_(), db.zero_())),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    sweep.check_gpu(uuid, initial=True)
    rows = []
    for name in ('maps_routing', 'maps_routing_1024'):
        cfg = json.loads((sweep.ROOT / f'{name}.json').read_text())
        run.setup_torch(cfg)
        torch.manual_seed(cfg['seed'])
        arrays, meta = data.load(cfg)
        width = arrays['train']['x_num'].shape[1] + sum(meta['cat_cardinalities'])
        for probe in (gather(cfg, arrays), backward(cfg, width)):
            for row in probe:
                sweep.check_gpu(uuid)
                rows.append([name, *row])
                print(*rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['workload', 'operation', 'block', 'variant', 'median_ms'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
