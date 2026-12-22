# Ensemble overhead on Cadia GPU 0

These measurements use an H100, BF16, compiled model forwards and the
repository batch sizes. The reference is the compiled native indexed model.
The active model uses fused ReLU and dropout, autotuned grouped linear layers
and first-layer Gram Muon with two K partitions. It uses direct input only
for workloads without numerical embeddings. Inactive-member carry is unchanged.

**Recommendation.** Keep the defaults and select per workload. For stock
Maps, try compiled gathering with Torch Gram when optimizing warmed steps,
or keep native for the best measured validation RMSE. The strongest evidence
for grouped training is the time to the same validation score on California,
HomeCredit and Maps 1024. Check the [full training results](#full-training)
before using any configuration exported from the short screen.

The two compiled comparison CSVs use `H100-0` for the same GPU. The runner
checks the device UUID before export.

## Stock Maps, 64 models, batch 1024, widths 256–512

Three steady training steps were captured with Nsight Systems. The
[per-kernel measurements](ensemble-kernels.csv) include launch geometry.
The table sums GPU kernel durations by the phase in which the CPU launched them,
including launches from the backward worker thread. These durations omit
CPU gaps. Phase timers and the kernel totals answer different questions.

| Measurement per step | Native indexed | Tuned direct |
|---|---:|---:|
| Gather, three index kernels | 0.358 ms | 0.358 ms |
| Forward | 48 launches, 1.801 ms | 27 launches, 1.285 ms |
| Backward | 43 launches, 1.703 ms | 33 launches, 1.384 ms |
| Separate first-layer bias reduction | fused with other work | 0.027 ms |
| Separate hidden bias reductions | fused with other work | 0.077 ms |
| Zeroing unwritten parameter-gradient slots | part of indexed backward | 0.020 ms |
| Optimizer zero_grad | 0 launches | 0 launches |

- [Line 40](../../heterogeneity-overhead.md#1-forward-forward-phase-plus-gather).
  Indexed routing still selects participating activations and parameter slices
  and restores the output order. Several native kernels fuse indexing with
  casting, so attributing their full duration to indexing would overstate the
  cost. The launch counts above include the head. The comparison also changes
  layout, GEMMs and epilogues. The dense comparison isolates the routing policy.
- **Line 41.** The count conversion to a host list runs on a cache miss or
  explicit subset. Neither steady forward trace contained a CUDA runtime
  synchronization call. Dynamo still reported breaks at the inference-tensor
  check, list conversion and version comparison. The new compiled indexed
  path validates the cache in Python and passes the resulting indices to the
  compiled tensor operations. Index buffers remain dynamic when equal-size
  subsets change. The active path deliberately leaves the compact model
  outside Dynamo because of plan changes, tuning and custom autograd.
- **Line 44.** The 16.7 ms estimate in the root Markdown came from an RTX
  A4000 experiment. The H100 traces still gather 65,536 independently shuffled
  rows per step. The numerical input accounts for 0.345 ms of 0.358 ms.
  Direct input removes the later feature-column rearrangement.
  A shared batch would change training semantics.
- **Backward.** Optimizer zero_grad clears references by default. The separate
  Triton zeroing kernel fills the slots with no writer in the current layer.
  Deleting it would expose uninitialized gradients. Bias gradients sum dZ in
  FP32 and round before the FP32 parameter write. The combined standalone
  bias and zeroing work costs about 0.125 ms per stock step.

### Isolated alternatives

[Raw microbenchmarks](ensemble-probes.csv) report the median of nine groups
of ten GPU calls. The table sums per-layer medians for the backward probes.
These stand-alone durations include different launch and cache effects from
the trace. They should only be compared within a row.

| Probe | Maps, ms | Maps 1024, ms |
|---|---:|---:|
| Current gather | 0.355 | 0.355 |
| Flattened index_select | 0.207 | 0.207 |
| One Triton program per numerical row | 0.196 | 0.196 |
| Compiled indexing | 0.190 | 0.189 |
| Compiled index_select | 0.189 | 0.190 |
| Clear unwritten gradients only | 0.043 | 0.062 |
| Clear all gradients before the products | 0.055 | 0.099 |
| Current bias, 128 rows and 4 warps | 0.088 | 0.101 |
| Bias, 128 rows and 8 warps | 0.076 | 0.084 |
| Full-width Torch sum and copy | 0.128 | 0.146 |

Compiled indexing preserves arbitrary input strides and the per-member draw.
The optional `kernels.compile_gather` switch uses it. The row kernel remains
a probe. Keep targeted zeroing. The best warp change saved only 12–17 µs
in isolation. The probes check the reduction with integer-valued BF16 data,
so changing the floating-point reduction order still warrants a separate
accuracy check before adopting it. A dense sum would also need a scatter
when slots are reordered or removed.

### Final wheel

The wheel used on Cadia matched all 42 Python and C++ source files under
`src/tabpackage`. The expanded GPU suite passed 916 tests with 11 skips,
including the BF16 and FP16 cancellation cases and the dynamic pack
regression. Test compilation caches were reset between independent tracing
backends. They were retained throughout each removal sequence.

The [refreshed timings](compiled-comparison-final.csv) cover the updated
code. The GPU guard accepted 146 of 160 cases and stopped on contention.
No accepted case had compilation during the measured window or a compact
backend fallback. Six Z-order and eight Hilbert-order COO cases are still
pending. Their older measurements remain in the initial screen only.
These paired cases keep the original gather and automatic shape
policy to isolate the same choices as the first screen. All eight indexed
native models compiled as one graph with zero breaks. Repeated changes
of shape in full training are evaluated separately below.

| Workload | Native ms | Tuned grouped ms | Native / grouped |
|---|---:|---:|---:|
| California | 6.75 | 7.79 | 0.87× |
| California 1024 | 21.60 | 10.43 | 2.07× |
| HomeCredit | 26.94 | 9.95 | 2.71× |
| HomeCredit 1024 | 75.69 | 18.28 | 4.14× |
| Maps | 11.64 | 11.51 | 1.01× |
| Maps 1024 | 35.85 | 29.04 | 1.23× |
| Small synthetic | 5.06 | 5.99 | 0.84× |
| Heterogeneous synthetic 1024 | 22.89 | 14.91 | 1.54× |

Torch Gram remained fastest among the measured stock Maps configurations
at 10.76 ms/step. On small synthetic, native measured 5.06 ms and standard
Triton replay 5.13 ms. Their ordering switched from the initial screen.
Avoid selecting a default from a single short window.

### Initial compiled screen

The [160-case comparison](compiled-comparison.csv) used the original routing
cache boundary, before the graph and gather changes. The worker completed all
20 settings for every workload. There were no active fallbacks or new graphs
in measured steps. Each entry is one 10-step window after 10 warmup steps.
Treat small differences as provisional.

| Workload | Native indexed, ms | Dense, ms | Skip, ms | Tuned grouped, ms | Fastest observed | Speedup |
|---|---:|---:|---:|---:|---|---:|
| California | 7.15 | 7.42 | 11.16 | 7.63 | Native | 1.00× |
| California 1024 | 21.86 | 23.91 | 18.79 | 10.41 | Tuned grouped | 2.10× |
| HomeCredit | 27.70 | 27.25 | 33.75 | 10.77 | Tuned grouped | 2.57× |
| HomeCredit 1024 | 76.98 | 76.38 | 81.36 | 18.38 | Tuned grouped | 4.19× |
| Maps | 11.93 | 12.57 | 13.35 | 11.67 | Torch Gram, 11.01 ms | 1.08× |
| Maps 1024 | 36.32 | 39.28 | 32.28 | 29.06 | Tuned grouped | 1.25× |
| Small synthetic | 6.33 | 5.24 | 5.76 | 5.07 | Triton standard replay, 4.21 ms | 1.50× |
| Heterogeneous synthetic 1024 | 23.08 | 25.66 | 19.03 | 15.02 | Tuned grouped | 1.54× |

In the first Maps rerun after moving the cache checks, the native forward
compiled as one graph with zero breaks, down from six graphs and six breaks.
The grouped path produced two forward graphs and the trace still points to
the explicit `_run_compact` boundary. These runs took 11.64 and 11.58 ms
per step, respectively, with conventional gathering.

### Maps after the routing change

[Three paired rounds](maps-gather.csv) used the same GPU, data hashes,
sampled hyperparameters and batch size. Round two reversed the order.
The entries are medians of the three 10-step windows, in milliseconds.

| Backend | Regular gather | Compiled gather | Whole step, regular | Whole step, compiled |
|---|---:|---:|---:|---:|
| Native indexed | 0.373 | 0.228 | 11.673 | 11.498 |
| Indexed with Torch Gram | 0.375 | 0.228 | 10.775 | 10.597 |
| Tuned grouped, direct input | 0.371 | 0.231 | 11.583 | 11.438 |

Compiled gathering reduced step time in all nine pairs. The best setting
saved 9.2% of step time versus the original gather on the revised native
baseline. With compiled gather on both sides, Torch Gram saved 7.8%.
The grouped backend spent about 136–139 ms on plan selection at first use,
outside the measured steady-state window.

## Fixed removal schedule

The [validation results](validation.csv) include 18 three-epoch runs with
compiled gathering, before restricting autotuning to full batches. All
18 retained the expected IDs and passed a predictor state-dictionary
round trip. The comparison below keeps both the dataset and model draws
fixed. Each cell gives warmed ms/step in the first, second and third epoch.
These timers include host launch gaps and can exceed the sum of phase times.

| Workload | Members | Native | Tuned grouped | Other finalist |
|---|---|---|---|---|
| California | 64→42→21 | 7.14 / 8.64 / 7.42 | 9.93 / 8.76 / 8.66 | — |
| California 1024 | 64→42→21 | 21.43 / 14.42 / 8.53 | 9.80 / 9.60 / 8.84 | — |
| HomeCredit | 16→10→5 | 26.73 / 21.42 / 13.10 | 10.83 / 10.79 / 10.68 | — |
| HomeCredit 1024 | 16→10→5 | 75.61 / 52.92 / 30.59 | 17.76 / 11.66 / 9.71 | — |
| Maps | 64→42→21 | 11.40 / 8.25 / 6.44 | 11.07 / 8.79 / 6.69 | Torch Gram 10.47 / 8.09 / 7.02 |
| Maps 1024 | 64→42→21 | 35.69 / 24.08 / 13.31 | 28.52 / 20.68 / 9.76 | — |
| Small synthetic | 8→5→2 | 5.08 / 5.03 / 4.56 | 5.70 / 5.62 / 5.47 | Triton replay 3.94 / 3.64 / 3.58 |
| Heterogeneous synthetic 1024 | 64→42→21 | 22.86 / 15.23 / 8.85 | 14.44 / 9.00 / 7.57 | — |

On Maps, native overtook Torch Gram at 21 members. The selector chooses
one configuration at launch. Switching optimizer implementations during
training would also require transferring optimizer state.

The first native step after Maps shrank to 42 members took 11.87 s with
three new graphs and zero breaks. Eliminating cache-related breaks still
leaves new graph compilation for changed shapes. The grouped Maps run
spent 50.76 s in plan selection including compilation, of which 35.87 s
was for batches of 275 or 583 rows. The new policy skips tuning for those
sizes. It keeps all per-member shuffles, partial batches and evaluation.
The [rerun with the updated tuner](validation-tail.csv) reduced the number
of selections from 90 to 45. Validation and test RMSE were identical to the
first grouped run. Later runs reused compilation caches, so the change in
wall time cannot be attributed entirely to this policy.

HomeCredit 1024 took 360.6 s native and 136.1 s grouped across three epochs.
Validation log loss was 0.14788 and 0.14708 respectively. On California 1024,
the grouped run started with faster warmed steps but took 79.4 s overall
versus 57.9 s native. Compilation caches are shared between runs. The
timings include first-use effects and the single seed cannot establish
convergence parity.

## Padded Triton parity

The broader GPU suite exposed the same BF16 ReLU error in all four padded
linear variants. In block two, member 1, channel 93, the dot product was
0.0836585164 and the BF16 bias was −0.08349609375. Adding in FP32 before
rounding left a positive residue of 0.000162. Native CUDA `baddbmm` rounded
the product first, yielding zero. ReLU therefore passed a gradient through
only the fused calculation. This accounted for the 28 failing entries of
the weight gradient. The paired references use CUDA 13.2 and PyTorch 2.15
on this H100. The single-output projection used a fused add in these tests.

The prefix and COO epilogues now share that observed rounding policy.
The compact grouped backend retains its separate FP32 bias contract.
The original backbone tolerances remain unchanged. The initial screen
predates this correction and its four padded linear timings are historical.
None of the eight selected configurations uses these four linear kernels.

## Compilation during natural removal

The original compiled model specialized on the number of members.
After a few changes to pack size and switches between training and
evaluation, Dynamo hit the default limit of eight recompilations for
`_forward_impl`. Those preliminary runs are excluded. The shape guard
in `PackView` compared a runtime dimension to a Python integer. It now
uses the output weight's leading dimension when called by TabPack.
The `dynamic_pack` switch requests dynamic shapes for the forward and
optional compiled gather. The strict validation runner raises on reaching
the recompilation limit. California and Maps used the default of eight.
The first strict HomeCredit run stopped after epoch 42 when the pack
shrank to two members. Both HomeCredit widths use a benchmark-only
limit of 32 for every backend. The library leaves Dynamo's limit unchanged.

On a CPU reproduction with 13 successive pack sizes and alternating
training and evaluation, dynamic tracing previously exhausted a test cap
of 24 graphs. With the symbolic pack size it needed two graphs. On the
H100 native California completed 60 epochs. In the first 20 steps of
each epoch, new graphs were observed in epochs 1 and 20 only. The compact
backend still calls its explicitly disabled custom autograd path.

### Full training

The [validation CSV](validation.csv) records the configured training runs
under `full`. The two synthetic jobs used the original automatic shape
policy and fixed epoch counts. The six real workloads use the dynamic
policy on both sides. All use compiled models and compiled gathers. The
finalists were selected from the earlier screen, before looking at test
metrics. Time includes compilation, checkpoint synchronization, validation
and ensemble selection. Training can stop at different epochs. The runner
records the time of the first validation result at least as good as the
best native validation value. Lower is better for both metrics. A dash
indicates that the run missed this target. HomeCredit uses log loss and
the other workloads use RMSE.

| Workload | Variant | Epochs | Training s | To target s | Validation | Test |
|---|---|---:|---:|---:|---:|---:|
| California | Native | 60 | 86.9 | 83.0 | 0.443020 | 0.424423 |
| California | Grouped | 60 | 46.1 | 29.5 | 0.442121 | 0.422123 |
| California 1024 | Native | 60 | 101.3 | 89.1 | 0.443318 | 0.422548 |
| California 1024 | Grouped | 60 | 44.7 | 17.8 | 0.440292 | 0.424454 |
| HomeCredit | Native | 54 | 1219.9 | 714.2 | 0.145835 | 0.087784 |
| HomeCredit | Grouped | 60 | 735.9 | 415.5 | 0.145828 | 0.087805 |
| HomeCredit 1024 | Native | 44 | 2355.7 | 1784.4 | 0.146149 | 0.088627 |
| HomeCredit 1024 | Grouped | 47 | 747.2 | — | 0.146153 | 0.088613 |
| Maps | Native | 57 | 122.9 | 77.9 | 0.161259 | 0.161211 |
| Maps | Torch Gram | 53 | 100.5 | — | 0.161278 | 0.161272 |
| Maps | Grouped | 47 | 78.8 | — | 0.161337 | 0.161316 |
| Maps 1024 | Native | 44 | 167.4 | 146.1 | 0.161262 | 0.161174 |
| Maps 1024 | Grouped | 51 | 143.1 | 70.9 | 0.161231 | 0.161277 |
| Synthetic 1024 | Native | 4 | 29.2 | 25.9 | 0.082115 | 0.082531 |
| Synthetic 1024 | Grouped | 4 | 21.2 | — | 0.082205 | 0.082601 |
| Small synthetic | Native | 3 | 9.1 | 5.8 | 0.061426 | 0.062639 |
| Small synthetic | Triton replay | 3 | 1.7 | 1.7 | 0.058633 | 0.058748 |
| Small synthetic | Grouped | 3 | 2.3 | 2.2 | 0.061201 | 0.060881 |

Grouped training finished sooner on all eight workloads. Five matched or
beat the native validation target. HomeCredit 1024 had the largest absolute
wall-time saving, 26m 49s, but missed the target by 0.00000434. These
single-seed runs share compilation caches. They measure observed training
time, including different stopping points, without establishing statistical
equivalence. In both experiments every restored predictor matched its
original on the first test batch and scored the complete test split.

On stock Maps, native reached validation RMSE 0.161259 in 57 epochs.
Torch Gram finished in 53 epochs at 0.161278 and the grouped model in
47 epochs at 0.161337. Neither reached the native target. On Maps 1024
the grouped model improved validation RMSE from 0.161262 to 0.161231 but
its test RMSE increased from 0.161174 to 0.161277. The fastest warmed
step, fastest training run and best validation result may be different.

## Reproduction

From an environment with PyTorch, Triton and the datasets, set
`PYTHONPATH=src:.` and select a single authorized idle GPU by UUID. Use a
fresh results directory for a new revision. Repeat the trace for
`native-padded-indexed-skip0` and `tuned-direct`.
The validation commands use the [original finalists](../../common/configs/selected/)
from the short comparison. They apply the same gather and dynamic shape
policy to each paired run. To validate a fresh selection, replace
`--selected common/configs/selected` with `--selected .cache/selected` after
all cases have completed.

```bash
case_name=tuned-direct
TORCH_LOGS=graph_breaks nsys profile --sample=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  --output="$case_name" python dev/fvelikon/maps_comparison.py --mode nvtx \
  --workload maps_routing --case "$case_name" --out .cache/profile
python dev/fvelikon/probe_overhead.py --out .cache/overhead.csv
python dev/fvelikon/maps_comparison.py --mode timing --compare-gather --rounds 3 \
  --workload maps_routing --case native-padded-indexed-skip0 \
  --case native-torch_gram-indexed-skip0 --case tuned-direct --out .cache/gather
python -m common.sweep --compare --out .cache/compare
python -m common.sweep_status .cache/compare --csv .cache/compare.csv --select .cache/selected
python dev/fvelikon/validate_integration.py --compile-gather --out .cache/validation \
  --shrinking --selected common/configs/selected
python dev/fvelikon/validate_integration.py --compile-gather --out .cache/validation \
  --selected common/configs/selected --workload synthetic_small --workload synthetic_hetero_1024
python dev/fvelikon/validate_integration.py --compile-gather --dynamic-pack \
  --out .cache/validation --selected common/configs/selected \
  --workload california --workload california_1024 --workload maps_routing \
  --workload maps_routing_1024
python dev/fvelikon/validate_integration.py --compile-gather --dynamic-pack \
  --recompile-limit 32 --out .cache/validation --selected common/configs/selected \
  --workload homecredit --workload homecredit_1024
python dev/fvelikon/summarize_validation.py .cache/validation --csv .cache/validation.csv
```

The removal experiment assigns each member a budget of one, two or three
epochs according to its original ID modulo three. It checks ordered survivors.
The full experiment follows each workload's configured training limit and
early stopping policy. It records validation history, checks the predictor
state dictionary round trip, and scores the restored predictor on held-out
test rows. Throughput selection never reads held-out metrics.

The validation CSV lists per-epoch active counts, first-step time and the
mean duration of steps 11–20, including host launch gaps. CUDA events exclude
the initial epoch shuffle and final evaluation. Total training wall time
includes both. Each validation target is the best native validation score
for the same run type and workload. A blank time to target means the run
missed it. Selection time sums only the autotuner entries still cached
at the end. Evictions can make it an underestimate.
