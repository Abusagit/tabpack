"""Plan-local CUDA event tuning for overwrite-only backbone products."""

import itertools
import statistics
import time
from functools import partial

import torch
from triton.runtime.errors import OutOfResources

from .fixed_slot_matrix import FixedSlotGemm, LinearDescriptors

# Keep K=32 to preserve reduction order. Include both orientations of the
# rectangular tile, e.g. for X @ W.T vs dY.T @ X.
CANDIDATES = ((64, 64, 4), (64, 64, 8), (128, 64, 8), (64, 128, 8))


def _measure(launch):
    launch()  # Compile and populate caches outside the timed interval.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    for event in events:
        event.record()
    events[0].record()
    for event in events[1:]:
        launch()
        event.record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in itertools.pairwise(events))


def _select(candidates, launch, measure=_measure):
    times = {}
    winner = None
    for name, candidate in candidates:
        try:
            times[name] = measure(partial(launch, candidate))
        except OutOfResources:
            if candidate is None:
                raise
            continue
        if winner is None or times[name] < times[winner[0]]:
            winner = (name, candidate)
    # Retain the original for marginal differences within timing noise.
    if times[winner[0]] >= 0.97 * times['original']:
        winner = ('original', None)
    return winner[1], {'winner': winner[0], 'ms': times}


class AutotunedGemm:
    """One instance per cached batch, layout, participant set and layer."""

    def __init__(self, original, shapes, active, selected, device, member_major):
        self.original = original
        self.device = device
        self.geometry = LinearDescriptors(
            shapes, original.batch, active, member_major, selected
        )
        for name in ('batch', 'inputs', 'outputs', 'bias_size', 'weight_size'):
            setattr(self, name, getattr(original, name))
        self.choices = {}
        self.results = {}

    def _candidates(self, op):
        yield 'original', None
        previous = None
        for bm, bn, warps in CANDIDATES:
            if previous != (bm, bn):
                gemm = FixedSlotGemm(
                    getattr(self.geometry, op),
                    self.geometry.selected,
                    device=self.device,
                    tile=(bm, bn, 32),
                    specialize=True,
                )
                previous = (bm, bn)
            yield f'{bm}x{bn}w{warps}', (gemm, warps)

    def _run(self, op, a, b, out, original, **kwargs):
        # The original and all candidates overwrite exactly the same active
        # slots. Reuse the same dropout seed, never repeat an optimizer update.
        def launch(choice):
            if choice is None:
                original()
            else:
                gemm, warps = choice
                gemm.run(a, b, out, num_warps=warps, **kwargs)

        key = (
            op,
            a.dtype,
            b.dtype,
            out.dtype,
            kwargs.get('relu_mask') is not None,
            kwargs.get('dropout_keep') is not None,
            kwargs.get('dropout_seed') is not None,
        )
        if key not in self.choices:
            with torch.cuda.device(self.device):
                if (
                    not self.geometry.selected
                    or torch.cuda.is_current_stream_capturing()
                ):
                    original()
                    return
                started = time.perf_counter()
                choice, result = _select(self._candidates(op), launch)
                result['selection_wall_ms'] = 1000 * (time.perf_counter() - started)
                self.choices[key] = choice
                self.results[str(key)] = result
        launch(self.choices[key])

    def forward(self, x, weight, bias, out, **epilogue):
        self._run(
            'forward',
            x,
            weight,
            out,
            partial(self.original.forward, x, weight, bias, out, **epilogue),
            bias=bias,
            **epilogue,
        )

    def backward(self, dz, x, weight, dx, dw, db):
        backward = self.original.backward
        if dx is not None:
            self._run(
                'input_grad',
                dz,
                weight,
                dx,
                partial(backward, dz, x, weight, dx, None, None),
            )
        if dw is not None:
            self._run(
                'weight_grad',
                dz,
                x,
                dw,
                partial(backward, dz, x, weight, None, dw, None),
                round_output=True,
            )
        if db is not None:
            backward(dz, x, weight, None, None, db)
