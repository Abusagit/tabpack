"""One instrumenter for timing / torch.profiler / NVTX (nsys, ncu) / memory.

It is installed into the training loop via ``tabpackage._instrument.set_instrumenter``
and receives these phases every step::

    gather -> forward -> loss -> backward -> optimizer -> zero_grad -> step_end()

plus ``eval`` and ``epoch_end()`` once per epoch. ``common.run`` also uses it for
inference (phase ``infer``).

What is measured is set by a `Schedule`, with the same meaning as
``torch.profiler.schedule``: starting at ``start_step``, each cycle is ``wait`` skipped
steps, ``warmup`` steps (run, not recorded) and ``active`` recorded steps; the cycle is
repeated ``repeat`` times. ``active=0`` means "the rest of the epoch" (one cycle, no
wait/warmup): the window then also covers ``eval`` and the epoch glue (checkpointing,
ensembles, pack replacement).

Per mode, "recorded" means:

* ``timing``  CUDA events around every phase of every active step;
* ``memory``  ordered allocator samples per phase of every active step;
* ``torch``   ``torch.profiler.schedule(wait, warmup, active, repeat)``: one trace per
  active block (``trace.json``, or ``trace-<k>.json`` when ``repeat > 1``);
* ``nvtx``    one ``cudaProfilerStart/Stop`` capture range per active block (nsys with
  ``--capture-range-end=repeat:<repeat>`` writes one report per block), and NVTX
  ``tabpack.<phase>`` ranges.
"""

import contextlib
import csv
import dataclasses
import json
import statistics
import traceback
import weakref
from collections import defaultdict
from contextvars import ContextVar
from pathlib import Path

import torch

from common.sparsity import backbone_sparsity

MODES = ('none', 'timing', 'torch', 'nvtx', 'memory')
STEP_START_PHASES = ('gather', 'infer')  # first phase of a training / inference step

# The training runner can create separate instrumenters for individual epochs.
_training_peaks = ContextVar('training_peaks', default=None)


def _save_peaks():
    peaks = _training_peaks.get()
    if peaks is not None:
        for key, peak in (
            ('train_peak_allocated_mib', torch.cuda.max_memory_allocated()),
            ('train_peak_reserved_mib', torch.cuda.max_memory_reserved()),
        ):
            peaks[key] = max(peaks.get(key, 0), peak / 2**20)


@contextlib.contextmanager
def training_memory(out: Path, instrumenter):
    """Keep the peak across profiler resets, including unprofiled steps."""
    peaks = {}
    torch.cuda.reset_peak_memory_stats()
    token = _training_peaks.set(peaks)
    try:
        yield peaks
    except torch.cuda.OutOfMemoryError as exc:
        # Keep the location and recent completed phases even if the allocator
        # cannot provide counters after the failure.
        diagnostic = {
            'error': str(exc),
            'completed_steps': getattr(instrumenter, 'step', None),
            'last_phase': getattr(instrumenter, 'last_phase', None),
            'failed_step': getattr(instrumenter, 'step', None),
            'failed_epoch': getattr(instrumenter, '_epoch', None),
            'failed_phase': getattr(instrumenter, '_pending_memory_phase', None),
            'recent_memory_samples_mib': getattr(
                instrumenter, 'memory_samples_mib', []
            )[-12:],
        }
        try:
            _save_peaks()
            stats = torch.cuda.memory_stats()
            diagnostic.update(
                allocated_mib=torch.cuda.memory_allocated() / 2**20,
                reserved_mib=torch.cuda.memory_reserved() / 2**20,
                inactive_split_bytes=stats.get('inactive_split_bytes.all.current'),
                allocation_retries=stats.get('num_alloc_retries'),
            )
        except Exception as error:  # noqa: BLE001 (preserve the original OOM)
            diagnostic['counter_error'] = str(error)
        try:
            diagnostic.update(peaks)
            diagnostic['traceback'] = traceback.format_tb(exc.__traceback__)
            (out / 'oom.json').write_text(json.dumps(diagnostic, indent=2) + '\n')
        except Exception as error:  # noqa: BLE001 (preserve the original OOM)
            exc.add_note(f'Could not save OOM diagnostics: {error}')
        raise
    else:
        _save_peaks()
    finally:
        _training_peaks.reset(token)


class StepLimitReached(Exception):
    """End a benchmark training run immediately after a completed optimizer step."""


PHASES = (
    'gather',
    'forward',
    'loss',
    'backward',
    'optimizer',
    'zero_grad',
    'eval',
    'infer',
)


@dataclasses.dataclass
class Schedule:
    start_step: int
    active: int  # 0 = until the end of the epoch
    wait: int = 0
    warmup: int = 0
    repeat: int = 1

    def __post_init__(self) -> None:
        if min(self.active, self.wait, self.warmup) < 0 or self.repeat < 1:
            raise ValueError(f'invalid schedule: {self}')
        if self.active == 0 and (self.wait or self.warmup or self.repeat != 1):
            raise ValueError(
                'active=0 (whole epoch) cannot be combined with wait, warmup or repeat'
            )

    @property
    def cycle(self) -> int:
        return self.wait + self.warmup + self.active

    @property
    def total(self) -> int:
        """Steps covered by the whole schedule (0 = until the end of the epoch)."""
        return self.cycle * self.repeat

    def where(self, step: int) -> tuple[int, str]:
        """(cycle index, 'wait' | 'warmup' | 'active') of an absolute step."""
        if self.active == 0:
            return 0, 'active'
        k, pos = divmod(step - self.start_step, self.cycle)
        if pos < self.wait:
            return k, 'wait'
        if pos < self.wait + self.warmup:
            return k, 'warmup'
        return k, 'active'


class Instrumenter:
    def __init__(
        self,
        mode: str,
        out: Path,
        schedule: Schedule,
        capture_phase: str | None = None,
        torch_options: dict | None = None,
        layer_timings: bool = False,
        stop_after: int | None = None,
    ):
        """capture_phase (nvtx mode only): instead of one capture range per active
        block, open cudaProfilerStart/Stop around each occurrence of this phase in
        active steps. Use it for ncu on `backward`: autograd launches its kernels from
        a worker thread, which per-thread NVTX filters (`--nvtx-include`) cannot see,
        while the capture range is process-wide.

        torch_options: `torch.profiler.profile` arguments; record_shapes,
        profile_memory and with_stack default to True."""
        assert mode in MODES, mode
        assert capture_phase is None or mode == 'nvtx', 'capture_phase needs nvtx'
        self.mode, self.out = mode, Path(out)
        self.schedule = schedule
        self.capture_phase = capture_phase
        self.torch_options = {
            'record_shapes': True,
            'profile_memory': True,
            'with_stack': True,
            **(torch_options or {}),
        }
        self.step = 0
        self.active = False  # inside the schedule window
        self.done = False
        self.truncated = False
        self._capturing = False  # nvtx: inside a cudaProfilerStart/Stop range
        self._events = defaultdict(list)  # phase -> [(cycle, start_ev, end_ev)]
        self.memory_samples_mib = []
        self._pending_memory_phase = None
        self._prof = None
        self._n_traces = 0
        self._window_events = None
        self.num_steps = 0  # completed active steps, excluding wait and warmup
        self.stop_after = stop_after
        self.layer_timings = layer_timings
        self._layer_handles = []
        self._layer_events = defaultdict(list)
        self._record_layers = False
        self.track_sparsity = False
        self._model_ref = None
        self._sparsity = []
        self._epoch = 1
        self.last_phase = None

    track_compilation = False

    @staticmethod
    def _compile_counts():
        from torch._dynamo.utils import counters

        return counters['stats']['unique_graphs'], sum(counters['graph_break'].values())

    def _track_graphs(self, name):
        if self.step == 0:
            if name == 'forward':
                self._before_forward, self._initial_breaks = self._compile_counts()
            elif name == 'loss':
                self._forward_graphs = self._compile_counts()[0] - self._before_forward
        if (
            name in STEP_START_PHASES
            and self._recording(name)[0]
            and not hasattr(self, '_timed_start')
        ):
            self._timed_start = self._compile_counts()[0]

    def record_kernels(self, config, model, optimizer, backend):
        layers = [b.linear for b in model.backbone.blocks] + [model.output]
        self.kernel_dispatch = {
            'settings': dataclasses.asdict(config),
            'optimizer': type(optimizer).__name__,
            'layers': [],
        }
        active = (
            {}
            if backend is None
            else {
                (0 if layer is None else layer + 1): block
                for block, _, layer in backend.layers
            }
        )
        if (
            self.track_compilation
            and hasattr(self, '_timed_start')
            and hasattr(self, '_forward_graphs')
        ):
            graphs, breaks = getattr(self, '_timed_end', None) or self._compile_counts()
            self.kernel_dispatch['compilation'] = {
                'forward_graphs': self._forward_graphs,
                'timed_graphs': graphs - self._timed_start,
                'graph_breaks': breaks - self._initial_breaks,
            }
        for i, layer in enumerate(layers):
            row = {'linear': type(active.get(i, layer)).__name__}
            if i in active:
                row['epilogue'] = (
                    config.square_epilogue if i else config.rectangular_epilogue
                )
            elif hasattr(layer, '_prefix_cache'):
                row['full_pack_batches'] = sorted(layer._prefix_cache)
                row['coo_plans'] = len(getattr(layer, '_coo_cache', {}))
            plan = getattr(optimizer, '_plans', {}).get(layer)
            if plan is not None:
                obj = plan[1]
                row.update(
                    plan=type(obj).__name__, captures=obj.captures, replays=obj.replays
                )
            runtime = getattr(optimizer, '_grouped_runtimes', {}).get(id(layer.weight))
            if runtime is not None and runtime.plan is not None:
                row['bx'] = runtime.plan.wide_backend
            self.kernel_dispatch['layers'].append(row)
        if backend is not None:
            if config.backbone_autotune:
                self.kernel_dispatch['autotune'] = backend.tuning_results()
            self.kernel_dispatch.update(
                active_calls=backend.calls,
                fallbacks=backend.fallback_calls,
                active_ids=backend.ids.copy(),
                syncs=backend.syncs,
            )

    def attach_model(self, model):
        """Time the actual packed modules, including indexed backbone calls."""
        if self.track_sparsity:
            self._model_ref = weakref.ref(model)
        if not self.layer_timings:
            return
        modules = [('num_module', model.num_module), ('cat_module', model.cat_module)]
        for i, block in enumerate(model.backbone.blocks):
            modules.extend(
                (f'backbone.blocks.{i}.{name}', getattr(block, name))
                for name in ('linear', 'activation', 'dropout')
            )
        modules.append(('output', model.output))
        for name, module in modules:
            if module is not None:
                self._attach_layer(name, module)

    def _attach_layer(self, name, module):
        def begin(_module, _args):
            if self._record_layers:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                starts.append(event)

        def end(_module, _args, _result):
            if self._record_layers:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                self._layer_events[name].append((starts.pop(), event))

        starts = []
        self._layer_handles.extend(
            (module.register_forward_pre_hook(begin), module.register_forward_hook(end))
        )

    def close(self):
        for handle in self._layer_handles:
            handle.remove()
        self._layer_handles.clear()
        if self.active:
            self.truncated = True
            self._end()

    @property
    def start_step(self) -> int:
        return self.schedule.start_step

    # >>> tabpackage._instrument protocol

    def phase(self, name: str):
        self.last_phase = name
        # The window opens at the first phase of step `start_step` (not at the previous
        # epoch's `eval`, which runs while the step counter already equals start_step).
        if (
            self.mode != 'none'
            and not self.active
            and not self.done
            and self.step == self.start_step
            and name in STEP_START_PHASES
        ):
            self._begin()
        if not self.active:
            if self.mode == 'memory':
                return self._memory_phase(name, False, 0)
            return contextlib.nullcontext()
        if self.track_compilation:
            self._track_graphs(name)
        if name in STEP_START_PHASES:
            if (
                self._model_ref is not None
                and self._recording(name)[0]
                and (not self._sparsity or self._sparsity[-1]['epoch'] != self._epoch)
            ):
                self._sparsity.append(
                    {
                        'epoch': self._epoch,
                        'step': self.step,
                        **backbone_sparsity(self._model_ref()),
                    }
                )
            self._maybe_start_capture()
        if self.mode == 'memory':
            return self._memory_phase(name, *self._recording(name))
        return self._phase(name)

    def step_end(self) -> None:
        if self.active and self.schedule.where(self.step)[1] == 'active':
            self.num_steps += 1
        if self.active and self.mode == 'torch' and self.schedule.active:
            self._prof.step()
        if self._capturing and self.capture_phase is None:
            k, kind = self.schedule.where(self.step)
            nxt_k, nxt_kind = self.schedule.where(self.step + 1)
            if kind == 'active' and (nxt_kind != 'active' or nxt_k != k):
                self._stop_capture()
        self.step += 1
        if (
            self.active
            and self.schedule.active
            and self.step >= self.start_step + self.schedule.total
        ):
            if self.track_compilation:
                # Validation or a later pack change can trigger more compilation.
                self._timed_end = self._compile_counts()
            self._end()

        if self.step == self.stop_after:
            raise StepLimitReached

    def epoch_end(self) -> None:
        self._epoch += 1
        if self.active and self.schedule.active == 0:
            self._end()

    # >>> internals

    def _recording(self, name: str) -> tuple[bool, int]:
        """Whether the current step is an active (recorded) one, and its cycle."""
        k, kind = self.schedule.where(self.step)
        if name == 'eval' and self.schedule.active:
            return False, k  # eval is only part of whole-epoch windows
        return kind == 'active', k

    @contextlib.contextmanager
    def _phase(self, name: str):
        recording, k = self._recording(name)
        if self.mode == 'timing' and recording:
            s, e = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            s.record()
            self._record_layers = self.layer_timings and name in ('forward', 'infer')
            try:
                yield
            finally:
                self._record_layers = False
            e.record()
            self._events[name].append((k, s, e))
        elif self.mode == 'torch':
            # Annotate every step; the profiler schedule decides what is recorded.
            with torch.profiler.record_function(f'tabpack/{name}'):
                yield
        elif self.mode == 'nvtx':
            capture = recording and name == self.capture_phase
            if capture:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            # '.' not '/': ncu's --nvtx-include treats '/' as a range-nesting separator.
            with torch.cuda.nvtx.range(f'tabpack.{name}'):
                yield
            if capture:
                torch.cuda.synchronize()  # wait for kernels from all threads
                torch.cuda.cudart().cudaProfilerStop()
        else:
            yield

    @contextlib.contextmanager
    def _memory_phase(self, name, recording, cycle):
        # Retain this name if the phase fails, including during warmup or before
        # the profiling window. Between phases an OOM has no assigned phase.
        self._pending_memory_phase = name
        if not recording:
            yield
            self._pending_memory_phase = None
            return
        torch.cuda.synchronize()
        _save_peaks()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()
        yield
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        mib = 2**20
        inactive = after.get('inactive_split_bytes.all.current')
        retries = 'num_alloc_retries'
        self.memory_samples_mib.append(
            {
                'epoch': self._epoch,
                'step': self.step,
                'cycle': cycle,
                'phase': name,
                'allocated_before': before['allocated_bytes.all.current'] / mib,
                'allocated_peak': after['allocated_bytes.all.peak'] / mib,
                'allocated_after': after['allocated_bytes.all.current'] / mib,
                'reserved_before': before['reserved_bytes.all.current'] / mib,
                'reserved_peak': after['reserved_bytes.all.peak'] / mib,
                'reserved_after': after['reserved_bytes.all.current'] / mib,
                'inactive_split_after': None if inactive is None else inactive / mib,
                'allocation_retries': (
                    after[retries] - before[retries]
                    if retries in before and retries in after
                    else None
                ),
            }
        )
        self._pending_memory_phase = None

    def _maybe_start_capture(self) -> None:
        """nvtx: open a capture range at the first step of each active block."""
        if self.mode != 'nvtx' or self.capture_phase is not None or self._capturing:
            return
        if self.schedule.where(self.step)[1] == 'active':
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            self._capturing = True

    def _stop_capture(self) -> None:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        self._capturing = False

    def _begin(self) -> None:
        self.active = True
        torch.cuda.synchronize()
        if self.mode == 'torch':
            sch = self.schedule
            self._prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=(
                    torch.profiler.schedule(
                        wait=sch.wait,
                        warmup=sch.warmup,
                        active=sch.active,
                        repeat=sch.repeat,
                    )
                    if sch.active
                    else None
                ),
                on_trace_ready=self._save_trace,
                **self.torch_options,
            )
            self._prof.start()
        elif self.mode == 'timing':
            self._window_events = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            self._window_events[0].record()
        print(
            f'[profiling] {self.mode}: window started at step {self.step} '
            f'({self.schedule})',
            flush=True,
        )

    def _end(self) -> None:
        torch.cuda.synchronize()
        self.active, self.done = False, True
        self.out.mkdir(parents=True, exist_ok=True)
        if self.mode == 'torch':
            self._prof.stop()  # whole-epoch window: triggers _save_trace
            self._prof = None
        elif self.mode == 'nvtx' and self._capturing:
            self._stop_capture()
        elif self.mode == 'timing':
            self._window_events[1].record()
            torch.cuda.synchronize()
        print(f'[profiling] {self.mode}: window ended at step {self.step}', flush=True)

    def _save_trace(self, prof) -> None:
        """torch.profiler on_trace_ready: one trace per active block."""
        self.out.mkdir(parents=True, exist_ok=True)
        k = self._n_traces
        self._n_traces += 1
        suffix = '' if self.schedule.repeat == 1 else f'-{k}'
        trace = self.out / f'trace{suffix}.json'
        prof.export_chrome_trace(str(trace))
        table = prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=80)
        (self.out / f'operators{suffix}.txt').write_text(table + '\n')
        if self.torch_options['profile_memory']:
            _write_operator_memory(
                self.out / f'operator-memory{suffix}.csv', prof.events()
            )
        steps = self.num_steps
        if self.schedule.active:
            steps = min(self.schedule.active, steps - k * self.schedule.active)
        if steps > 0:
            _try_summarize(trace, self.out / f'trace-summary{suffix}.json', steps)
        print(f'[profiling] torch: wrote {trace}', flush=True)

    def summary(self) -> dict:
        """Per-phase statistics for report.json (timing / memory modes)."""
        res: dict = {
            'mode': self.mode,
            'schedule': dataclasses.asdict(self.schedule),
            'num_steps': self.num_steps,
            'window_complete': self.done and not self.truncated,
        }
        if self.mode == 'torch':
            res['traces'] = self._n_traces
        if hasattr(self, 'kernel_dispatch'):
            res['kernel_dispatch'] = self.kernel_dispatch
        if self._sparsity:
            res['backbone_sparsity'] = self._sparsity
        if self.mode == 'timing' and self._events:
            torch.cuda.synchronize()
            if self.layer_timings:
                res['layer_forward_ms'] = {
                    name: _stats([s.elapsed_time(e) for s, e in events])
                    for name, events in self._layer_events.items()
                }
            ms = {
                name: [(k, s.elapsed_time(e)) for k, s, e in evs]
                for name, evs in self._events.items()
            }
            res['phase_ms'] = {
                name: _stats([v for _, v in x]) for name, x in ms.items()
            }
            if self.schedule.repeat > 1:
                res['phase_ms_per_cycle'] = [
                    {
                        name: _stats(vals)
                        for name, x in ms.items()
                        if (vals := [v for c, v in x if c == k])
                    }
                    for k in range(self.schedule.repeat)
                ]
            if self._window_events and self.done:
                res['window_ms'] = self._window_events[0].elapsed_time(
                    self._window_events[1]
                )
        if self.mode == 'memory':
            res['memory_samples_mib'] = self.memory_samples_mib
            by_phase = defaultdict(list)
            for sample in self.memory_samples_mib:
                by_phase[sample['phase']].append(sample)
            res['phase_memory_mib'] = {
                name: {
                    'max_peak': max(r['allocated_peak'] for r in rs),
                    'max_reserved_peak': max(r['reserved_peak'] for r in rs),
                    'max_peak_over_before': max(
                        r['allocated_peak'] - r['allocated_before'] for r in rs
                    ),
                    'mean_after_minus_before': statistics.fmean(
                        r['allocated_after'] - r['allocated_before'] for r in rs
                    ),
                }
                for name, rs in by_phase.items()
            }
        return res


def _write_operator_memory(path, events):
    """Write signed net device memory per event, excluding nested operations."""
    with path.open('w', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(
            (
                'start_us',
                'end_us',
                'profiler_step',
                'phase',
                'operator',
                'self_device_bytes',
                'caller',
            )
        )
        for event in events:
            delta = event.self_device_memory_usage
            if not delta:
                continue
            step = phase = caller = ''
            parent = event
            while parent is not None:
                # PyTorch groups numbered steps under the name "ProfilerStep*".
                name = parent.trace_name or parent.name
                if parent.name.startswith('tabpack/'):
                    phase = parent.name.removeprefix('tabpack/')
                elif name.startswith('ProfilerStep#'):
                    step = name.removeprefix('ProfilerStep#')
                elif not caller and parent is not event and '::' in parent.name:
                    caller = parent.name
                parent = parent.cpu_parent
            rows.writerow(
                (
                    event.time_range.start,
                    event.time_range.end,
                    step,
                    phase,
                    event.name,
                    delta,
                    caller,
                )
            )


def _stats(ms: list[float]) -> dict:
    return {
        'median': statistics.median(ms),
        'mean': statistics.fmean(ms),
        'total': sum(ms),
        'count': len(ms),
    }


def _try_summarize(trace: Path, out: Path, steps: int) -> None:
    """Per-phase kernel summary via the existing dev/pepilica helper (if importable)."""
    try:
        from tabpack_experimental.benchmark import summarize_trace
    except ImportError:
        return
    try:
        summary = summarize_trace(json.loads(trace.read_text()), steps, True, PHASES)
        out.write_text(json.dumps(summary, indent=2, default=str) + '\n')
    except Exception as e:  # noqa: BLE001  (a convenience; never fail the run on it)
        print(f'[profiling] trace summary skipped: {e!r}', flush=True)
