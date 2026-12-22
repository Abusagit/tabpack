# common/: one way to run, time and profile TabPack

Every experiment goes through `python -m common.run CONFIG`, which calls the real
`tabpackage.train`, so there are no copied training loops. Profiling is attached through
small hooks in the library (`src/tabpackage/_instrument.py`). These hooks do nothing
unless profiling is turned on, so results stay comparable across people, kernels and GPUs.

```
common/
  run.py           CLI: train or infer, with optional profiling. Defines VARIANTS (where kernels plug in)
  profiling.py     Instrumenter: timing | torch | nvtx | memory
  data.py          datasets: synthetic, california-sklearn, TabReD (maps-routing, homecredit-default, ...)
  configs/*.json   base workloads
  configs/selected/*.json   compiled configurations used in the H100 comparison
  tests/           tests (run them in Docker or in the local env)
  docs/heterogeneity-overhead.md   where heterogeneity costs time (forward, backward, optimizer)
```

## 0. Environment

There are two ways to get the same environment: the Docker image (option A) or a local
virtualenv without Docker (option B). Both use the same pinned packages
(`docker/requirements.txt` and `docker/requirements-dev.txt`), so numbers are comparable.

| | A. Docker | B. Local virtualenv |
|---|---|---|
| needs | Docker access (`docker` group), NVIDIA container toolkit | [uv](https://docs.astral.sh/uv/), nothing else (no root, no CUDA toolkit) |
| torch / CUDA | 2.15.0 + CUDA 13.2 (driver ≥ 580) | same by default; older drivers: see options below |
| nsys / ncu | included | **not included**: use system-installed Nsight, or option A |
| ncu on hosts that restrict GPU counters to root | `docker/run.sh --root` | only if you have root (or the admin sets `NVreg_RestrictProfilingToAdminUsers=0`) |

### A. Docker

The single image works on A4000 (sm_86), Hopper (sm_90) and Blackwell (sm_100/sm_120).
It contains CUDA 13.2, torch 2.15.0+cu132, Triton, Nsight Systems and Nsight Compute.
The host needs NVIDIA driver ≥ 580.

The image is published on Docker Hub as `abusagit/tabpack:cu132` (also tagged
`abusagit/tabpack:torch2.15.0-cu132`), so you don't need to build it:

```bash
export IMAGE=abusagit/tabpack:cu132   # docker/run.sh uses $IMAGE (default: locally built tabpack:cu132)
docker pull $IMAGE                    # once: 6.9 GB download, 22 GB on disk
export CUDA_VISIBLE_DEVICES=0         # pick a FREE GPU first (nvidia-smi / gpu_check on shared boxes)
docker/run.sh pytest common/tests -q  # must pass before you trust numbers
docker/run.sh                         # interactive shell
```

To build it yourself instead (after changing `docker/`): `docker/build.sh`, which tags
`tabpack:cu132`; leave `IMAGE` unset to use it.

The repo is mounted at `/workspace`, so edits on the host take effect immediately and you
don't need to rebuild. All outputs go to `.cache/` in the repo, owned by your own user.

### B. Local virtualenv (no Docker)

```bash
env/setup.sh                          # once: creates .venv-tabpack with uv (about 6 GB)
source env/activate.sh                # every new shell; sets PYTHONPATH and caches like the image
export CUDA_VISIBLE_DEVICES=0         # pick a FREE GPU first
pytest common/tests -q                # run from the repo root
python -m common.run common/configs/synthetic_small.json
```

- Run everything **from the repo root**: configs, outputs (`.cache/`) and tests use
  repo-relative paths.
- `env/activate.sh` does what the image does: it puts `src/`, `dev/pepilica/src/` and the
  repo on `PYTHONPATH` (no install needed, edits take effect immediately), and sets
  `TRITON_DEFAULT_FP_FUSION=1`, `TORCH_CUDA_ARCH_LIST` and the Triton/Inductor/ruff caches
  under `.cache/`.
- This is separate from the repo's own `uv sync` environment (`.venv`, `uv.lock`), which
  pins torch 2.7.1+cu126 and can't run on Blackwell.

Options for `env/setup.sh` (environment variables):

| variable | default | meaning |
|---|---|---|
| `TORCH_VERSION` / `TORCH_INDEX` | `2.15.0` / `cu132` | torch build; needs driver ≥ 580. `2.14.1` / `cu130` also needs ≥ 580; `2.11.0` / `cu128` for drivers 570–579 (latest torch built for CUDA 12.8) |
| `PYTHON` | `3.12` | Python version (uv downloads it if missing) |
| `DEV` | `1` | `0` skips the dev tools (onnx, ruff, ty, polars, xdoctest) |
| first argument | `.venv-tabpack` | where to create the venv; pass the same path to `source env/activate.sh PATH` |

Example: `TORCH_VERSION=2.11.0 TORCH_INDEX=cu128 env/setup.sh .venv-cu128`. Results from
a different torch or CUDA build aren't directly comparable: say which one you used.

## 1. Data

| `dataset` in config | where it is read from |
|---|---|
| any, with `"data": "path.npz"` | one `.npz` with `<split>.x_num`, `<split>.x_cat`, `<split>.y` arrays (e.g. written by `dev/nosorozhek/scripts/prepare_tabred.py`); preprocessed like raw TabReD |
| `synthetic` | generated on the fly; size is set in the config's `synthetic` block |
| `california-sklearn` | downloaded automatically by scikit-learn into `data/california-sklearn/` on first use |
| TabReD: `maps-routing`, `homecredit-default`, `cooking-time`, `delivery-eta`, `ecom-offers`, `homesite-insurance`, `sberbank-housing`, `weather` | `data/tabred/<name>/` as downloaded below: `x_num.npy`, `x_bin.npy`, `x_cat.npy`, `y.npy`, `info.json`, `splits/default/{train,val,test}.npy`. For `maps-routing` and `homecredit-default`, a paper-recipe cache in `.cache/maps-routing-paper/` or `.cache/homecredit-paper/` takes priority when compatible |

Data is looked up in `data/` at the repo root (gitignored), then `.cache/data/`; a config can set `"data_root"` to use another directory.

Paper-cache lookup is enabled by default. Its `metadata.json` must record the
source `dataset`, preprocessing `seed` and `data_root` (the root containing
`tabred/<dataset>` or `<dataset>`). These must match the run, including an explicit
`task_type` when supplied. All three splits must have labels and the declared
feature shapes. Legacy caches without source metadata and incomplete or
incompatible caches fall back to standard TabReD loading. Model widths, batch
size and optimizer settings do not affect eligibility. Set `use_paper_cache`
to `false` to skip this lookup.

**Preprocessed cache.** Preprocessing a TabReD dataset takes up to ~80 s (Maps Routing).
The first run caches the result in `data/preprocessed/<name>-seed<seed>.npz` (plus a
`.json` with metadata), and later runs load it in seconds. It's rebuilt automatically when
any source file changes (re-download) or the preprocessing code changes
(`PREPROCESS_VERSION` in `common/data.py`). Delete `data/preprocessed/` to force a
rebuild, or set `"cache_preprocessed": false` in a config to bypass it. Synthetic and
California data aren't cached; they take about a second.

For raw directories, numeric features are quantile-normalised, binary and categorical features are ordinal-encoded, and the regression target is standardised (train split only).

### Downloading TabReD datasets

Datasets are **not downloaded during a run**. Download them once, before the first run, with
Yandex's official [`tabred`](https://github.com/yandex-research/tabred) tool. Run it on the
host, from the repo root (it needs [uv](https://docs.astral.sh/uv/)), so the files land in
`data/tabred/` (gitignored), where both the Docker container and the local env find them:

```bash
uvx --with six tabred download maps-routing --output-path data/tabred      # one dataset
uvx --with six tabred download maps-routing homecredit-default --output-path data/tabred
uvx --with six tabred download all --output-path data/tabred               # all eight
```

- `--with six` works around a packaging bug in `kaggle` 2.2.5: it imports `six` without
  declaring it, so a plain `uvx tabred ...` fails with `No module named 'six'`.
- It needs a **Kaggle API token** in `~/.kaggle/kaggle.json`: Kaggle → Settings → API → *Create New Token*.
- `homecredit-default`, `homesite-insurance`, `sberbank-housing` and `ecom-offers` come
  from Kaggle competitions. Your Kaggle account must first accept each competition's rules
  on its Kaggle page, otherwise the download is refused. The tool tells you which ones.
- If a dataset is missing, `common.run` stops with the exact list of paths it checked and
  this command.

## 2. Run

```bash
# torch.profiler trace only (no nsys needed): writes trace.json, operators.txt, trace-summary.json
docker/run.sh python -m common.run common/configs/maps_routing.json --profile torch

# training; by default it times each phase in 5 steps of epoch `profile_epoch`, then stops
docker/run.sh python -m common.run common/configs/maps_routing.json

# choose the window: epoch 3, 20 steps; --steps 0 covers the whole epoch including eval
docker/run.sh python -m common.run common/configs/maps_routing.json --epoch 3 --steps 20

# torch profiler schedule: from epoch 3, 3 cycles of (2 wait, 1 warmup, 5 recorded) steps
# -> trace-0.json, trace-1.json, trace-2.json (one per cycle)
docker/run.sh python -m common.run common/configs/maps_routing.json --profile torch \
    --epoch 3 --wait 2 --warmup 1 --steps 5 --repeat 3

# inference: train 1 epoch (--max-epochs), then profile the predictor on test-split batches
docker/run.sh python -m common.run common/configs/maps_routing.json --mode infer --profile torch

# quick run that doesn't need any data
docker/run.sh python -m common.run common/configs/synthetic_small.json
```

### Schedule: which steps are recorded

The same options work for every `--profile` mode and mean the same as
[`torch.profiler.schedule`](https://pytorch.org/docs/stable/profiler.html#torch.profiler.schedule).
Starting at the first step of `--epoch`, a cycle of `wait + warmup + steps` steps is run
`--repeat` times, and only the `--steps` steps of each cycle are recorded:

```
--epoch E   --wait M --warmup Y --steps N --repeat X
            |  M skipped  |  Y run, not recorded  |  N recorded  |  x X cycles
```

| option | default | meaning |
|---|---|---|
| `--epoch E` | config `profile_epoch` (or 3) | the schedule starts at the first step of epoch E (train mode). In infer mode it starts at the first test batch, and its wait/warmup steps are the warmup |
| `--wait M` | 0 | steps skipped at the start of each cycle |
| `--warmup Y` | 1 (0 with `--steps 0`) | steps run but not recorded. Profilers skew the first step after they start, so keep at least 1 |
| `--steps N` | 5 | recorded steps per cycle. `0` = the rest of the epoch, including `eval` and the epoch glue (not combinable with wait/warmup/repeat) |
| `--repeat X` | 1 | number of cycles |

What each mode records over the schedule:
- `timing` and `memory`: only the recorded steps. With `--repeat > 1`, `report.json` also
  has `phase_ms_per_cycle`.
- `torch`: one trace per cycle: `trace.json`, `operators.txt`, `trace-summary.json`, or
  `trace-<k>.json` etc. when `--repeat > 1`.
- `nvtx`: one capture range (`cudaProfilerStart/Stop`) per cycle; see Nsight Systems below.

The schedule can run past the end of an epoch into the next one.

### Fixed-step runs and per-layer timings

`--num-steps` sets the execution budget for any profiler mode, including `none`.
`--steps` sets the number of steps recorded per profiling cycle. You can also set
`"num_steps": 15` in the config. The command-line value takes precedence.

From the repository root on a CUDA machine, run the California workload for 15
optimizer steps. The first two steps are the wait period, the next three warm up
the profiler, and the last ten contribute to the phase timings.

```bash
bash docker/run.sh python -m common.run common/configs/california_1024.json \
    --mode train --profile timing --num-steps 15 --wait 2 --warmup 3 --steps 10 \
    --out .cache/california-phase
```

In `.cache/california-phase/report.json`, a completed run has `num_steps: 15`,
`train_profile.num_steps: 10`, and `train_profile.window_complete: true`.
`train_profile.phase_ms` contains timings for forward, backward, optimizer, and
the other phases. Budgeted training starts profiling at epoch 1 unless you pass
`--epoch`. Reaching the budget ends training after gradients are cleared and
before the next evaluation or checkpoint.

To measure individual forward layers, repeat the same run with `--layer-timings`.
Keep the phase run separate because layer hooks add overhead, especially with
compilation.

```bash
bash docker/run.sh python -m common.run common/configs/california_1024.json \
    --mode train --profile timing --num-steps 15 --wait 2 --warmup 3 --steps 10 \
    --layer-timings --out .cache/california-layers
```

To list the slowest layers first, run this from the repository root:

```bash
jq '.train_profile.layer_forward_ms | to_entries | sort_by(-.value.mean)
    | map({layer: .key, mean_ms: .value.mean, calls: .value.count})' \
    .cache/california-layers/report.json
```

For example, `backbone.blocks.1.linear` is the second block’s linear layer.
Each entry reports call count, mean, median, and total time for the measured
forward calls. The hooks cover numerical and categorical embeddings, each block’s
linear, activation and dropout modules, and the output layer. Backward and
optimizer timings are per phase.

For inference, use the same layer command with `--mode infer` and a fresh
`--out` directory. The budget counts prediction batches and cycles through the
test split as needed. The training that prepares the predictor has its own epoch
budget. Read `infer_profile.layer_forward_ms` and `infer_profile.num_steps`
in that run’s report.

**Reading the clocks.** `train_wall_seconds` and `inference.seconds` use the host
clock with CUDA synchronization at the boundaries. Training includes model setup
and profiling overhead. The library's `training_loop_seconds` uses its own host
timer and is null when a step budget interrupts training. `phase_ms`, `window_ms`,
and `layer_forward_ms` measure elapsed CUDA events on the current stream, including
idle gaps between the events. The window includes its wait and warmup steps.

**Apple Silicon.** The native TabPack training API accepts `device='mps'` when
`torch.backends.mps.is_available()`. The CUDA event runner, Triton kernels, and
cuBLAS experiments here require NVIDIA hardware. For native MPS wall timing,
call `torch.mps.synchronize()` immediately before and after the measured region;
record PyTorch/macOS versions and whether CPU fallback is enabled. See the
[package's MPS version note](../README.md#installation) and the
[PyTorch MPS backend guide](https://docs.pytorch.org/docs/2.15/notes/mps.html).

**Run length without a step budget.** A profiled training run (any `--profile` except `none`) stops at the end
of the epoch in which the schedule finishes, so you don't wait for full training. Use
`--full-training` to train for the config's `max_epochs` anyway, or `--max-epochs K` to
set it explicitly. `--profile none` always uses the config's `max_epochs`. Infer mode
trains 1 epoch (`--max-epochs`), then runs exactly the schedule's steps over the test
batches (one pass with `--steps 0`). `report.json` records the `max_epochs` used.

`torch.profiler` options (`--profile torch`):

| option | default | meaning |
|---|---|---|
| `--torch-record-shapes` / `--no-torch-record-shapes` | on | record operator input shapes (`operators.txt` groups by shape) |
| `--torch-profile-memory` / `--no-torch-profile-memory` | on | record tensor allocations (memory timeline in the trace) |
| `--torch-with-stack` / `--no-torch-with-stack` | on | record Python stacks for every op (source lines in the trace; much larger traces and more profiler overhead, so turn it off for clean timings) |

### `--profile` modes

| mode | what it does | output in `--out` (default `.cache/runs/<name>-<mode>-<profile>-<variant>-<time>/`) |
|---|---|---|
| `none` | plain run, no hooks | `report.json` (wall time, peak memory) |
| `timing` (default) | CUDA events around each phase | `report.json → train_profile.phase_ms` (median, mean and total ms per phase) |
| `torch` | `torch.profiler` with `tabpack/<phase>` ranges | `trace.json` (open in https://perfetto.dev), `operators.txt`, `operator-memory.csv` with memory tracking on, and `trace-summary.json` if the optional summary helper is available |
| `memory` | Allocator samples per step and phase. Synchronizes CUDA, so time separately. | `phase_memory_mib` and `memory_samples_mib` under `train_profile` or `infer_profile` in `report.json` |
| `nvtx` | NVTX `tabpack.<phase>` ranges plus `cudaProfilerStart/Stop` around the window (or, with `--capture-phase P`, around phase P only); use it under nsys or ncu (see below) | whatever nsys or ncu writes |

### Backbone padding and training memory

Use the same config and schedule for two separate runs. Run from the repository
root on a CUDA machine with the dependencies installed.

```bash
for profile in timing memory; do
    python -m common.run common/configs/homecredit_1024.json \
        --profile "$profile" --sparsity --epoch 1 --warmup 3 --steps 10 \
        --stop-after-profile --out ".cache/homecredit_1024-$profile"
done
```

`--sparsity` samples the live pack at the first recorded training step in each
profiled epoch. Reading the shape buffers synchronizes CUDA before the phase
events, so leave this flag off for clean wall-clock measurements. Each entry
in `train_profile.backbone_sparsity` reports a one-based epoch, zero-based
training step, pack size, per-block values and totals. For each measure,
`padding_fraction` is `1 - active / capacity` or null for zero capacity.

| Measure | Padded reference |
|---|---|
| `weights` | All physical backbone linear weight slots, including unused depths |
| `gemm_macs_per_row` | Forward multiply-accumulates per batch row. Indexed execution skips members past their last block. Dense execution includes all members. |
| `muon_macs_per_iteration` | One standard Newton–Schulz iteration on all padded matrices. A matrix with short side m and long side n costs 2m²n + m³ multiply-accumulates. |

These are structural estimates. They exclude biases, embedding parameters and
the output head. Logical input counts include interleaved feature columns.
Grouped kernels and CUDA Graph replay may execute different work.

#### Plot speed against sparsity

Use Matplotlib and completed timing windows with one sparsity sample per report.
For example, vary the width distribution while keeping the dataset, batch size,
GPU and schedule fixed.

```bash
for config in homecredit homecredit_1024; do
    python -m common.run "common/configs/$config.json" --profile timing \
        --sparsity --epoch 1 --warmup 3 --steps 10 --stop-after-profile \
        --out ".cache/$config-timing"
done
python -m common.plot_sparsity --phase total --out .cache/speed.png \
    --report .cache/homecredit-timing/report.json .cache/homecredit_1024-timing/report.json
```

`--phase total` plots steps/s against weight padding. It divides 1,000 by the
sum of mean times in ms for the six training phases, excluding evaluation and
time between phases. For mean ms per step, use `forward` or `backward` against
forward GEMM padding, or `optimizer` against standard Muon padding.

For speedups, repeat `--pair` with matched baseline and candidate reports from
the same GPU. Each point uses the ratio of phase medians, or the ratio of
summed phase means for `total`.

```bash
python -m common.plot_sparsity --phase optimizer --out .cache/speedup.png \
    --pair .cache/homecredit_1024-timing/report.json .cache/homecredit-grouped/report.json
```

#### Locate memory spikes

`train_peak_allocated_mib` and `train_peak_reserved_mib` cover the entire
training call, including steps outside the profiling window. The memory
profile reports per-phase peaks in `max_peak` and `max_reserved_peak`.
`memory_samples_mib` lists each completed phase in order with epoch, step,
cycle, allocated and reserved MiB before, at peak and after, inactive split
MiB after the phase, and the number of allocation retries during the phase.
Reserved memory includes cached blocks. A large gap alone does not establish
fragmentation or a CUDA Graph leak.

If training raises a CUDA out-of-memory error, the runner attempts to write
`oom.json` in the output directory before propagating the exception. It includes
the exception, Python traceback, allocator counters and last observed phase
when available. Counters collected after the error may reflect freed tensors.
In memory mode, check `failed_epoch`, `failed_step` (zero-based), `failed_phase`
and `recent_memory_samples_mib` (up to 12 completed phases). Failures between
phases have no assigned phase. The diagnostic covers training only.

To find the operators behind a spike, trace a short window.

```bash
python -m common.run common/configs/homecredit_1024.json --profile torch \
    --epoch 1 --warmup 1 --steps 2 --stop-after-profile --out .cache/homecredit-torch
```

`operator-memory.csv` lists operators with nonzero net device memory changes
in bytes, excluding nested operations. It includes start and end times in µs
and, when available, the profiler step, phase and enclosing operator. Use
`trace.json` for individual allocations, frees and source stacks. Repeated
cycles produce `operator-memory-0.csv`, `operator-memory-1.csv` and so on.
`--no-torch-profile-memory` disables the memory events and CSV.

### Phases

Every measurement is split into the phases below. The names are the same in every
mode: `phase_ms` and `phase_memory_mib` keys in `report.json`, `tabpack/<phase>` ranges
in torch traces, and `tabpack.<phase>` NVTX ranges in nsys and ncu. The hooks are in
`src/tabpackage/_training.py` (`_train`, search for `_instrument.`).

| phase | when | what runs inside | heterogeneity overhead (see `docs/heterogeneity-overhead.md`) |
|---|---|---|---|
| `gather` | every step | `batch = {k: v[batch_idx]}`: each member gets its own shuffled rows, a `(P, B)` index gather copying P×B rows | constant cost, large on wide tables |
| `forward` | every step | `TabPack` forward under BF16 autocast: embeddings, padded `bmm`/`baddbmm` per block, output masks, per-member dropout, depth handling, head | padded GEMMs (all members cost as much as the widest), dropout masks, depth `where`/index copies |
| `loss` | every step | `loss_fn(y_pred, y)`, one loss per member | negligible |
| `backward` | every step | `losses.sum().backward()`: dX and dW of every padded GEMM, mask backward | about 2× the forward padding waste. Its kernels run on autograd's worker thread; see the ncu notes |
| `optimizer` | every step | `MuonAdamWPack.step()`: Muon (momentum + 5 Newton–Schulz iterations per block) for hidden weights, a per-parameter AdamW loop for the rest | **usually the largest phase** (60–75%): Newton–Schulz on padded matrices, AdamW launch overhead |
| `zero_grad` | every step | `optimizer.zero_grad()` (sets grads to `None`) | ~0 |
| `eval` | once per epoch, after the last step | evaluation of all members on `val` (padded forward in eval mode) | same padding as forward. Only inside the window with `--steps 0` |
| `infer` | per batch, `--mode infer` only | `TabPackPredictor` forward of the trained ensemble on the `test` split | inference cost of the selected ensemble members |

Not a phase: the epoch glue after `eval` (checkpoint copies, greedy ensemble updates,
replacing or removing finished members). With `--steps 0` it shows up as the gap between
`eval` and the next `gather` (`window_ms` minus the sum of the phases in timing mode).

`timing` uses CUDA events, so each phase's time is GPU time between its start and end
markers, including idle gaps if the CPU can't launch kernels fast enough. For launch-bound
phases (AdamW, small packs) also look at the torch trace, which shows CPU-side gaps.

### Nsight Systems (timeline)

```bash
docker/run.sh nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o .cache/runs/maps-nsys python -m common.run common/configs/maps_routing.json --profile nvtx
```
Open `.cache/runs/maps-nsys.nsys-rep` in the Nsight Systems GUI. For a text summary run
`nsys stats .cache/runs/maps-nsys.nsys-rep`.

The capture follows the schedule: there is one capture range per cycle. To get one report
per cycle, use `--capture-range-end=repeat:X` with the same X as `--repeat`. This writes
`maps-nsys.1.nsys-rep` … `maps-nsys.X.nsys-rep`:

```bash
docker/run.sh nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=repeat:3 -o .cache/runs/maps-nsys \
    python -m common.run common/configs/maps_routing.json --profile nvtx \
    --wait 2 --warmup 1 --steps 5 --repeat 3
```

All other `nsys profile` options (`--trace`, `--sample`, `--gpu-metrics-devices`,
`--cuda-memory-usage`, …) go before `python` as usual, since nsys is just the wrapping
command. The same holds for ncu below.

### Nsight Compute (per-kernel)

ncu needs GPU counter access. On our hosts only root has it, so use `--root` or contact your system administrator to enable GPU counters. Files are still handed back to your user afterwards.

Profile one phase of one step. The recommended way works for every phase, including
`backward`:

```bash
docker/run.sh --root ncu --profile-from-start off --set full \
    -o .cache/runs/maps-backward \
    python -m common.run common/configs/maps_routing.json --profile nvtx --steps 1 \
        --capture-phase backward
```
- `--capture-phase P` opens the profiler capture range (`cudaProfilerStart/Stop`) around
  phase `P` only. That range is process-wide, so it also catches kernels launched from
  autograd's worker thread.
- Don't use `--nvtx-include "tabpack.backward/"`. NVTX ranges belong to the thread that
  opened them, and backward kernels are launched from autograd's worker thread, so the
  filter catches only 2 of the ~47 backward kernels. For phases that run on the main
  thread (`forward`, `optimizer`, `gather`, ...) an NVTX filter does work:
  `ncu --nvtx --nvtx-include "tabpack.optimizer/" --profile-from-start off ...`. The
  trailing `/` marks a push/pop range. NVTX names use `.` because ncu reads `/` as
  nesting.
- Add `-k regex:<kernel name>` to target one kernel and `--launch-count N` to cap the
  number of kernels. Keep `--steps` small, because ncu replays every kernel many times.
- Open the `.ncu-rep` in the Nsight Compute GUI, or run `ncu -i FILE.ncu-rep --page details`.

## 3. Configs

A config is a JSON file with these fields:
- `dataset` and `seed`;
- `n_models`, plus the per-model search space: `widths`, `depth_min`/`depth_max`,
  `dropout_max`, log-uniform ranges for `adamw_lr`, `muon_lr` and `weight_decay`, and
  optionally `embedding_dims` + `init_scale`, which turn on cosine numerical embeddings;
- `batch_size`, `max_epochs` (`null` means run until the ensemble finalises),
  `model_patience`, `ensemble_patience`, `max_ensemble_size`;
- `inference_batch_size` and `profile_epoch`;
- optional: `forward_impl` (`indexed` by default, or `dense`), `muon_skip_zero_updates`
  (Ivan's flag), `autocast` (`"bfloat16"` or `null`), `data_root`, `cache_preprocessed`
  (default `true`).

Copy an existing config and change it; don't add command-line flags.

The shared benchmark suite has two configs per real dataset. Pass either JSON file
from `common/configs/` to `python -m common.run`.

| Dataset | Default hidden widths | Heterogeneous hidden widths |
|---|---|---|
| California Housing | `california.json` | `california_1024.json` |
| TabReD Maps-Routing | `maps_routing.json` | `maps_routing_1024.json` |
| TabReD HomeCredit | `homecredit.json` | `homecredit_1024.json` |

The default profile samples from 256, 384 and 512 (2× widest to narrowest).
The diverse profile samples from 64, 128, 256, 384, 512, 768 and 1024 (16×).
In both profiles each member independently draws one width uniformly with
replacement and uses it for all its hidden blocks. The paired configs use a separate
`width_seed` so depth, dropout, embeddings and optimizer hyperparameters match
member by member. These other settings can still vary between members.

California and Maps-Routing use 64 candidates. Both HomeCredit configs use the
16-candidate, batch-256 numerical embedding setup from the [first-layer Muon
benchmark](../dev/veleboks/results/muon-first-linear/current-speedups.json).

The two synthetic fixtures are `synthetic_small.json` for smoke tests and
`synthetic_hetero_1024.json` for a 64-member workload with widths 64–1024.
The older California compile and uniform-width recipes and the three-epoch
Maps-Routing smoke recipe are available in [the archive](configs/archive/).

All California configs use `california-sklearn`: California Housing (20640 rows, 8
features) from scikit-learn, downloaded automatically, with PR #2's seeded random
64/16/20 train/val/test split. (`dev/pepilica` used the tabpack-data archive's fixed
split instead: same data, different rows per split.)

Other supported keys:
- `autocast_dtype`: same as `autocast` (used by the PR #1 configs);
- `compile_model`, `compile_model_numerical_embeddings`, `compile_model_first_block`,
  `compile_optimizer_muon_newton_schulz` (the `*_compile` configs set `compile_model`);
- `data` + `task_type`: read one `.npz` with `<split>.x_num`, `<split>.x_cat`,
  `<split>.y` arrays instead of `dataset` (e.g. from
  `dev/nosorozhek/scripts/prepare_tabred.py`). If the file doesn't exist, `dataset` is
  used.

### Run a compiled workload

The [selected configs](configs/selected/) use the same data, model draws and
batch sizes as the [base workloads](configs/). From the repository root on
one idle CUDA device, compare the compiled baseline with grouped training.
These two commands use synthetic data and measure the last 10 of 20 steps.

```bash
export PYTHONPATH=src:.
python -m common.run common/configs/synthetic_hetero_1024.json --variant compiled \
    --profile timing --num-steps 20 --wait 7 --warmup 3 --steps 10 --out .cache/native
python -m common.run common/configs/selected/synthetic_hetero_1024.json \
    --profile timing --num-steps 20 --wait 7 --warmup 3 --steps 10 --out .cache/grouped
```

For a full run, replace the timing and step flags with `--profile none`.
Use `--variant compiled` only with the base files. The selected files set
their compile flags and kernels explicitly.

| Workload | Fastest warmed step measured on H100 | Config to use |
|---|---|---|
| California | Compiled native | [California](configs/selected/california.json) |
| California 1024 | Tuned grouped | [California 1024](configs/selected/california_1024.json) |
| HomeCredit, both widths | Tuned grouped | [HomeCredit](configs/selected/homecredit.json), [HomeCredit 1024](configs/selected/homecredit_1024.json) |
| Maps | Torch Gram | [Maps](configs/selected/maps_routing.json) |
| Maps 1024 | Tuned grouped with direct input | [Maps 1024](configs/selected/maps_routing_1024.json) |
| Heterogeneous synthetic 1024 | Tuned grouped with direct input | [Synthetic 1024](configs/selected/synthetic_hetero_1024.json) |
| Small synthetic | Compiled native | [Base config](configs/synthetic_small.json) with `--variant compiled` |

The files preserve the original comparison candidates. On small synthetic,
[Triton replay](configs/selected/synthetic_small.json) had the shortest
three-epoch run. In the updated step comparison, native took 5.06 ms and
replay took 5.13 ms. The [full training comparison](../dev/fvelikon/ensemble-overhead.md#full-training)
also enabled `compile_gather` on both sides and `dynamic_pack` on real datasets.

### Selecting training kernels

Omit `kernels` to preserve the workload's existing behavior. To change it, add
one of the following objects under the `kernels` key of a workload JSON file,
or pass the same dictionary as `tabpackage.train(..., kernels=...)`.

| Goal | Value of `kernels` |
|---|---|
| Padded native baseline | `{}` |
| Compile just the per-member batch gather | `{"compile_gather":true}` |
| Compile for shrinking packs | `{"compile_gather":true,"dynamic_pack":true}` |
| Torch Gram with compiled gathering on Maps | `{"muon":"torch","newton_schulz":"auto_gram","compile_gather":true}` |
| Triton linear with standard Newton–Schulz replay | `{"linear":"triton","muon":"triton","ns_cuda_graph":true}` |
| Replay only the Gram algorithm | `{"muon":"triton","newton_schulz":"auto_gram","gram_cuda_graph":true}` |
| Change only the first projection | `{"first_linear":"coo_z"}` |
| Grouped cuBLAS with Lt requested | `{"muon":"cublas","cublas_bx":"lt"}` |
| Group hidden layers and use Triton on the first | `{"layout":"active_hidden","first":{"linear":"triton"},"square_epilogue":"relu_dropout"}` |
| Group the whole backbone with Gram and split-K | `{"layout":"active_grouped_first","newton_schulz_algorithm":"gram","gram_split_k":4,"first_optimizer_tile":64,"rectangular_epilogue":"relu","square_epilogue":"relu_dropout"}` |
| Tune grouped backbone GEMMs | `{"layout":"active_grouped_first","backbone_autotune":true,"rectangular_epilogue":"relu_dropout","square_epilogue":"relu_dropout"}` |

Set `compile_model` at the top level to compile the forward. Set
`compile_optimizer_muon_newton_schulz` to true for native or Torch Muon
and false for Triton, cuBLAS or `active_grouped_first`. For cuBLAS remove
any conflicting `"use_cublas_muon": false` from the workload.
For padded layouts, `linear` sets all projections. Override `first_linear`,
`hidden_linear` or `output_linear` with `native`, `triton`, `coo_row`, `coo_z`
or `coo_hilbert`. For `active_hidden`, put the padded first-layer options
under `kernels.first`. For `active_grouped_first`, use `direct_input` only
without numerical embeddings. Choose one Triton replay flag at a time.

Use the default CLI variant with explicit kernels. Active layouts require a full
initial pack, BF16, explicit per-member hyperparameters and CUDA. Native layer
timers cannot measure the active backbone. See [Running comparisons](#running-comparisons)
for compilation checks and GPU selection.

`compile_gather` defaults to false and works with all layouts. It requires the
training data on CUDA. It compiles indexing of features and targets separately
from the model, preserving independent shuffles and short final batches. Set
`"compile_model": true` in the workload as well to compile the forward.

`dynamic_pack` requires `"compile_model": true`. It requests dynamic shapes
for the model and, when enabled, the compiled gather. Use this for runs
with frequent removals. The default lets PyTorch decide when to specialize.
Check full-epoch timings alongside steady steps because dynamic shapes
can change both compilation overhead and generated kernels.

`backbone_autotune` defaults to false. Both active layouts support it.
Training tunes only the configured training batch size. Short final batches
and other evaluation sizes use the configured grouped kernel. On first
use of each routed layer, the tuner measures forward, input gradient (when
needed) and weight gradient separately. It compares the configured grouped
kernel with specialized 64×64 tiles (4 or 8 warps) and 128×64 and 64×128 tiles
(8 warps). All use a reduction tile of 32. The tuner keeps the original unless
the candidate cuts the five-sample median by more than 3%. It reuses the same
dropout seed and writes only the outputs of the current product. It never
replays an optimizer update.

Warm up before measuring. First use includes JIT compilation and CUDA event
synchronization. Choices live in the layer's bounded plan cache and can change
after an active member or participant change. During CUDA Graph
capture, an uncached choice uses the original kernel. See
`train_profile.kernel_dispatch.autotune` for candidate times in milliseconds
and winners by layer. Compare whole steps and forward/backward phases with
the compiled native model separately. This switch selects among grouped
kernels only. It leaves the optimizer, bias reductions and transfers unchanged.

### Running comparisons

Every `common.sweep` run uses `torch.compile` on the model forward, including
the native baseline. The sweep also compiles PyTorch Newton–Schulz (standard
or Torch Gram) wherever that implementation is used. Triton and cuBLAS Muon
run their own kernels. Dynamic fixed-slot routing and its custom autograd
kernels run outside Dynamo. The compiler can capture the surrounding embedding,
first block in hidden-only mode, and output operations. Multiple graphs are
expected on these paths.

A run fails if the first forward produces no Dynamo graph or if Dynamo creates
a graph during the timing window. The report stores `forward_graphs`,
`timed_graphs` and `graph_breaks` in `train_profile.kernel_dispatch.compilation`.
These counters describe graph creation. They do not measure the fraction of
GPU work compiled.
Use a new results directory for the compiled sweep. Old eager directories
are still readable with `common.sweep_status`.

From the repository root with the package installed or `PYTHONPATH=src:.`,
preview the queue without a GPU. For a real run first check shared-server
reservations and processes. Set `CUDA_VISIBLE_DEVICES` to a single idle GPU's
full UUID. The runner checks utilization, memory and compute PIDs at startup
and checks for other compute processes before and after each case.

```bash
python -m common.sweep --out results --dry-run
# After selecting a free GPU, run the pilot or the full sweep.
python -m common.sweep --out results --pilot
python -m common.sweep --out results
python -m common.sweep_status results --csv progress.csv
```

The full sweep starts with matched native and active results, followed by
priority cases and the rest of the matrix. Reusing the directory resumes on the
same GPU, skipping completed cases. Add `--retry-errors` to repeat failures.
Use `--workload california` on both commands to restrict the selection. Use
a fresh output directory for changed code, data or settings. Each case saves
its input and status, a timing report on success and a traceback on failure.
A foreign GPU process, low disk space or eight consecutive failures stops the
worker. Check the log and GPU availability before resuming.

Each case runs 20 steps with 7 wait, 3 warmup and 10 measured steps. The CSV
reports speedup as compiled native time divided by case time on the same workload and
GPU. Step time sums six mean GPU phase times. Wall time includes startup work.
Inspect `train_profile.kernel_dispatch` for the final cached plans and active
fallback counts. The sweep shares a process and compiler caches across cases.
Confirm promising results in fresh processes and test numerical parity and
end-to-end quality before changing defaults.

### Comparing backends and exporting a config

Use the smaller comparison suite to measure 20 compiled settings per workload.
It covers indexed and dense routing, skipping zero updates, grouped and Lt
cuBLAS, Torch and Triton Muon, replay, alternative linear layers, and compact
hidden or first-and-hidden layers. The tuned cases benchmark each product on
its first use. Direct input is enabled only for eligible grouped first layers
without numerical embeddings.

```bash
python -m common.sweep --compare --out .cache/compare
python -m common.sweep_status .cache/compare --csv .cache/times.csv --select .cache/selected
python -m common.run .cache/selected/maps_routing.json --profile timing \
    --epoch 1 --wait 7 --warmup 3 --steps 10 --num-steps 20 --out .cache/recheck
```

Selection waits for all cases to finish and requires a valid native run.
It exports the lowest measured step time among eligible configurations,
including native. It checks the inputs, software environment, GPU and
dispatch, and excludes errors, fallbacks and compilation during measurement.
The output is a workload-specific candidate. Check repeated timings,
initialization and validation quality before adopting it. The library
defaults are unchanged. See [ensemble measurements](../dev/fvelikon/ensemble-overhead.md)
for the removal and checkpoint tests.

## 4. Adding a variant (your kernel)

`common/run.py` has one registry, `VARIANTS: name -> fn(train_kwargs) -> train_kwargs`.
To compare your implementation against `native`:

```python
def _my_kernel(kwargs):
    import my_kernels  # e.g. from dev/<you>/src, already on PYTHONPATH as a package

    my_kernels.install()  # e.g. swap LinearPack.forward / the optimizer implementation
    return kwargs  # or change kwargs, e.g. {**kwargs, 'optimizer': {...}}


VARIANTS = {'native': _native, 'compiled': _compiled, 'my_kernel': _my_kernel}
```
Then run `python -m common.run CONFIG --variant my_kernel`, using the same config, window
and GPU as the baseline. The phase names are unchanged, so `report.json` files and traces
can be compared directly.

## 5. Comparing runs

Every `report.json` records the environment (GPU, compute capability, torch, CUDA,
Triton), the config, the per-phase numbers, the peak memory and the wall time. When you
post results, include the run directory name and the GPU it ran on.

## 6. cuBLAS Muon

`common/` is based on Abusagit/tabpack
[`common_logic` commit dfe0b085](https://github.com/Abusagit/tabpack/tree/dfe0b0852f8ce9a65782267ae13653262c8f2430/common).
Set `"use_cublas_muon": true` in the JSON config to enable the experimental
grouped GEMM / cuBLASLt Muon backend. Missing or `false` keeps native Muon.
This requires CUDA >=12.5, BF16-capable CUDA hardware, a C++ compiler and `ninja`.
The extension source is bundled in `src/tabpackage/csrc/muon_grouped.cpp`.
It cannot be combined with compiled Muon. Forward/backward and AdamW are unchanged.

For a short warmed window that ends before validation/ensembling:

```bash
python -m common.run CONFIG --epoch 1 --wait 20 --warmup 3 --steps 20 \
    --stop-after-profile --out ../output
```

This is a speed check, not a quality/convergence experiment.
