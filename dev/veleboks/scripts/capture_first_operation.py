"""Capture real first-op tensors/dY from step23 of the canonical common.run."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def capture(out):
    import torch

    from common import run
    from tabpackage import _instrument, nn

    config = (
        ROOT / 'dev/veleboks/configs/homecredit-default-diverse-embeddings-grouped.json'
    )
    holder = {}
    original = nn.TabPack.__init__

    def clone(t):
        return t.detach().clone().as_subclass(torch.Tensor)

    def before(model, args):
        inst = _instrument.get_instrumenter()
        if inst is None or inst.step != 23 or 'inputs' in holder:
            return
        xn, xc = args
        emb = model.num_module
        linear = model.backbone.blocks[0].linear
        with torch.no_grad():
            x = model.pack_view(xn)
            cat = model.pack_view(model.cat_module(xc).float())
            holder['inputs'] = tuple(
                clone(t)
                for t in (
                    x,
                    cat,
                    emb.weight,
                    emb.bias,
                    emb.elementwise_affine_weight,
                    emb.elementwise_affine_bias,
                    linear.weight,
                    linear.bias,
                    emb.d_embedding,
                    linear.out_features,
                )
            )

    def after(_module, _args, output):
        inst = _instrument.get_instrumenter()
        if inst is not None and inst.step == 23 and 'inputs' in holder:

            def save_gradient(gradient):
                holder['dy'] = clone(gradient)

            output.register_hook(save_gradient)

    def initialize(model, *args, **kwargs):
        original(model, *args, **kwargs)
        model.register_forward_pre_hook(before)
        model.backbone.blocks[0].linear.register_forward_hook(after)

    nn.TabPack.__init__ = initialize
    try:
        report = run.main(
            [
                str(config),
                '--profile',
                'timing',
                '--epoch',
                '1',
                '--wait',
                '20',
                '--warmup',
                '3',
                '--steps',
                '1',
                '--stop-after-profile',
                '--out',
                str(out / 'capture-common'),
            ]
        )
    finally:
        nn.TabPack.__init__ = original
    assert 'inputs' in holder and 'dy' in holder
    assert list(holder['inputs'][0].shape) == [16, 256, 612]
    assert list(holder['inputs'][6].shape) == [16, 512, 20061]
    names = ('x', 'cat', 'ew', 'eb', 'aw', 'ab', 'w', 'bias', 'dimensions', 'widths')
    metadata = {
        'capture_step_zero_based': 23,
        'source': 'unmodified common.run/tabpackage.train; original grouped baseline',
        'capture_timing_not_a_performance_measurement': True,
        'environment': report['environment'],
        'config': report['config'],
        'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
        'sampled_hyperparameters': report['sampled_hyperparameters'],
        'data_hashes': report['data_hashes'],
        'tensors': {
            n: {
                'shape': list(t.shape),
                'stride': list(t.stride()),
                'dtype': str(t.dtype),
            }
            for n, t in zip(names, holder['inputs'])
        },
        'dy': {'shape': list(holder['dy'].shape), 'dtype': str(holder['dy'].dtype)},
        'math_flags': {
            'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'allow_bf16_reduced_precision_reduction': (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    cpu = {
        'inputs': tuple(t.cpu() for t in holder['inputs']),
        'dy': holder['dy'].cpu(),
        'metadata': metadata,
    }
    torch.save(cpu, out / 'first-operation.pt')
    (out / 'fixture.json').write_text(json.dumps(metadata, indent=2) + '\n')
    holder.clear()
    del cpu
    gc.collect()
    torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                'fixture': str((out / 'first-operation.pt').resolve()),
                'shapes': metadata['tensors'],
                'dy': metadata['dy'],
            }
        ),
        flush=True,
    )
    return out / 'first-operation.pt'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('../output/fixture'))
    a = p.parse_args()
    capture(a.out.resolve())


if __name__ == '__main__':
    main()
