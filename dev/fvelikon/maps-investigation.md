# Maps performance on the H100

## GPU 0 results, December 21

[Timing runs](maps-gpu0-timing.csv) on one idle H100 with the same data hashes
and sampled models across variants of each workload. The width is the largest
member. The 4096 draw is a separate stress test. All models used
`torch.compile` with custom grouped operations outside Dynamo. Each run
included seven wait steps, three warmup steps and ten timed steps. No Dynamo
graphs were created in the measured window. Every active variant performed
20 calls with zero fallbacks. Times exclude initial tuning and compilation.

Times in ms are medians across the paired runs shown.

| Max width | Pairs | Native fwd+bwd | Tuned direct fwd+bwd | Native step | Tuned direct step | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 3 | 3.88 | 2.93 | 11.83 | 11.47 | 1.03× |
| 1024 | 3 | 7.54 | 3.87 | 36.27 | 29.04 | 1.25× |
| 4096 | 1 | 44.60 | 8.82 | 687.91 | 229.78 | 2.99× |

Tuned direct uses `active_grouped_first`, both fused ReLU/dropout epilogues,
Gram with split-K 2, `backbone_autotune` and `direct_input`. Native uses
indexed linear layers and compiled padded Muon without zero-update skipping.
The extra native skip case took 31.66 ms at 1024 and 407.87 ms at 4096.
At 512 the optimizer still costs about 0.58 ms more than native, consuming
most of the forward and backward savings. These are throughput checks only.
Validation quality and the tuning cost as membership changes remain open.

### Kernel durations at width 4096

[Nsight Systems trace summary](maps-gpu0-nsys.csv) lists mean GPU duration
per launch position over three steady steps. The active and tuned cases
both gather the input so the comparison isolates the autotuner. Timings
below sum backbone matrix product kernels and exclude the head, standalone
transfers, activation kernels and bias reductions. Grouped forward includes
its fused epilogue. Native can execute epilogue work separately.

| Products per step | Native ms | Active ms | Tuned ms |
|---|---:|---:|---:|
| Four forward | 6.570 | 23.052 | 2.269 |
| Seven backward | 7.961 | 26.672 | 2.178 |

Hidden forward and dX together dropped from 39.58 ms to 2.35 ms. The
first hidden forward went from 254 to 99 registers per thread, with
12.79 ms falling to 0.82 ms. The tuned launch used a 128×64 tile and
eight warps. Specialization enables wide copies and removes redundant
masking, while tile and warp count also change. The trace cannot isolate
each contribution. Nsight Compute returned `ERR_NVGPUCTRPERM` under the
reservation owner. No hardware counter measurements are available.

## Historical GPU 7 checks, December 17

[GPU 7 phase measurements](maps-gpu7-phases.csv) are phase means in ms from
the same H100, with ten measured training steps after seven wait and three
warmup steps. PyTorch model compilation was enabled throughout. Both baseline
and active runs used matching data hashes and sampled hyperparameters, with
zero Dynamo graphs created during measurement. Both active variants executed
20 calls without fallback per workload.

| Workload | Variant | Forward + backward | Optimizer | Whole step |
|---|---|---:|---:|---:|
| Maps | Native | 3.766 | 7.597 | 11.744 |
| Maps | Active hidden only | 8.689 | 6.995 | 16.065 |
| Maps | Active grouped first | 10.687 | 8.013 | 19.083 |
| Maps 1024 | Native | 7.474 | 28.138 | 35.985 |
| Maps 1024 | Active hidden only | 15.168 | 24.025 | 39.571 |
| Maps 1024 | Active grouped first | 16.746 | 24.483 | 41.603 |

The grouped-first case uses fused ReLU and dropout in both layer types, Gram
with split-K 2, and 64×64 tiles. The hidden-only setup keeps the native first
block. The Maps 1024 optimizer saves 3.66 ms in the full active setup, while
forward and backward together cost 9.27 ms extra. Removing the active first
block still leaves a 7.69 ms forward/backward penalty. These phase boundaries
cannot separate GEMM, packing, carry, activation and launch time.

## Five checks

1. **Optimizer isolated.** With native linear layers, grouped cuBLAS took
   8.19 / 29.21 ms in the optimizer on Maps / Maps 1024. Standard Triton
   with CUDA Graph replay took 12.32 / 46.01 ms. Neither beat native at
   7.60 / 28.14 ms. Skipping zero updates for the native implementation is
   unmeasured with compilation. A two-step CPU test using actual Maps depths
   and reduced widths preserved weights and passed 64, 45, 30 and 15 matrices
   to Newton–Schulz instead of 64 at each depth. At the real padded shapes,
   that avoids 34.4% / 40.3% of standard NS multiply-accumulates if the same
   rows stay zero. The first layer never skips. Include the cost of the
   synchronizing nonzero operation, selection and scatter in GPU timing.
2. **Individual kernels.** The active implementation still carries inactive
   columns through the square blocks. Summing skipped widths over depth gives
   77.5 / 101.375 MiB of BF16 activation values carried in each direction per
   step, before counting reads and writes separately. These are logical bytes.
   Use the traces below to separate transfer kernels, pointwise carry and
   dropout, grouped GEMMs, optimizer and CPU launch gaps. No per-kernel
   latency or achieved occupancy has been measured for this revision.
3. **Tile and warp count.** [SM90 offline builds](maps-sm90-resources.csv)
   use Triton 3.9, CUDA 13.4 and BF16 signatures. The original cached H100
   binaries confirm 243 registers/thread for fused hidden forward and 232
   for fused first forward at 64×64 with four warps. Eight warps give 109 and
   152 in offline builds. With four warps and 128×128, the two fused kernels
   have 4,128 and 4,656 bytes of stack per thread and many local-memory
   instructions. Even eight warps spill with fused 128×128. Only the separate
   epilogue is in the 128×128 timing plan. Register counts and static
   instruction counts alone do not predict execution time.
4. **Standard vs Gram.** For each rectangular first-layer member let
   `m = min(width, 1002)`, `n = max(width, 1002)`, `R = m²n`, `S = m³`.
   Standard NS uses `10R + 5S` multiply-accumulates for five steps. The active
   Gram recurrence with a restart after step two uses `4R + 14S`. It reduces
   this count when `n/m > 1.5`. Summed over the saved widths, the Gram to
   standard ratios are **0.834** and **1.095**. For Maps 1024, 13 members
   have width 1024 and seven have width 768. These nearly square matrices
   dominate the cost. The estimates exclude tile rounding and split-K
   reductions. Compare the two algorithms at each split before choosing.
   The Torch Gram reference uses its own automatic policy. After replacing
   the symbolic sort, full-graph Dynamo capture with the eager backend
   matched eager CPU output at widths 256, 384, 512, 768 and 1024 against
   1002, plus a 1024 square matrix. CUDA Inductor verification remains open.
5. **Direct first-layer input.** Maps has 64 members, batch 1024, width 1002
   and no numerical embeddings. Gathering every input column materializes
   a 125.25 MiB BF16 tensor. The opt-in `direct_input` path uses member-major
   strides for forward, dX and dW. It bypasses the column gather, retaining
   any required dtype conversion or contiguity copy. The output remains
   batch-major. Numerical embeddings still require explicit column mapping.
   CPU Triton interpreter tests covered reordered IDs, removed members,
   partial tiles, width 1002 and gradients. BF16 GPU checks remain pending.

## Reproduction

Run from the checkout with `PYTHONPATH=src:.` and the benchmark environment.
The first commands require no GPU. The code generation check uses the CUDA
toolkit and Triton with an explicit SM90 target.

```bash
CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 python -m pytest -q common/tests/test_maps_kernels.py
CUDA_VISIBLE_DEVICES="" python dev/fvelikon/maps_codegen.py > resources.csv
CUDA_VISIBLE_DEVICES="" python dev/fvelikon/maps_comparison.py --out maps --mode plan > maps-plan.json
```

The timing plan has 23 cases per workload and three passes, reversing order
on pass two. The model forward uses torch.compile for each case. PyTorch
Newton–Schulz uses torch.compile whenever applicable. Active custom kernels
stay outside Dynamo. The opt-in backbone tile and warp count are independent
of first-layer optimizer tiles. They leave existing settings unchanged.

For each GPU launch, verify authorization and idleness of Cadia GPU 7, then
set CUDA_VISIBLE_DEVICES to its full UUID. Use local temporary storage for
the profilers. Run correctness, timing and profiling separately. The hardware
counter policy on Cadia requires authorized profiling access for Nsight
Compute. The installed Systems CLI can capture kernel events without those
counters.

```bash
python -m pytest -q common/tests/test_maps_kernels.py
python dev/fvelikon/maps_comparison.py --mode timing --out maps
nsys profile --sample=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --output=maps-gram \
    python dev/fvelikon/maps_comparison.py --mode nvtx --workload maps_routing_1024 --case gram-k2 --out maps
nsys stats --report cuda_gpu_kern_sum maps-gram.nsys-rep
ncu --profile-from-start off --section LaunchStats --section Occupancy \
    --kernel-name 'regex:.*(grouped_dot|active_slot_mm|active_slot_dx|active_slot_dw|_feature_columns|_pack_matrix|_unpack_matrix).*' \
    --launch-count 20 --export maps-gram \
    python dev/fvelikon/maps_comparison.py --mode nvtx --workload maps_routing_1024 --case gram-k2 --out maps
```

Use distinct trace names for each case. Compare `gram-k2` with
`gram-k2-b64-w4-relu_dropout-direct1`, `gram-k2-b64-w8-relu_dropout-direct0`,
`standard-k2` and `native-padded-indexed-skip0`. Keep profiler times separate
from the ten-step timing results.

## December 21 update on grouped linear autotuning

The wide Maps sweep measured **44.45 ms native vs 53.38 ms grouped** for
forward plus backward at maximum width 4096. Those numbers sum the two phase
medians. Packing, dropout, carry, bias, the head and autograd are included.
The 89.47% estimate describes unused MACs in the indexed padded linear
layers. Neither number gives the execution time of an individual kernel.

The first GEMM used dynamic strides, and both grouped implementations loaded
alignment information as ordinary descriptor values. The new implementation
checks each participating descriptor on the host. It specializes unit
strides, shows Triton the common power-of-two alignment and drops input
masks only for complete tiles. A removed member's weight slot can still
misalign later slots. The check includes the actual offsets.

[SM90 offline builds](maps-sm90-tuning.csv) for the 4096 draw, first and
second blocks, at 64×64 with four warps gave these register counts per thread.
Both columns include the simplified random dropout predicate where applicable.

| Operation | Generic | Specialized |
|---|---:|---:|
| First forward | 232 | 101 |
| First dW | 168 | 80 |
| Hidden forward | 254 | 99 |
| Hidden dX | 126 | 72 |
| Hidden dW | 128 | 64 |

The specialized hidden forward has 18 static 128-bit copy instructions
versus zero in the generic build. The first projection still has K=1002.
Its specialized forward has narrower copies. Shared memory increases from
24 to 32 KiB in hidden forward and from 8 to 24 KiB in first forward.
These are compiler outputs. Achieved occupancy, memory stalls and latency
require measurements on an idle GPU. The GPU 0 results above use separate timing runs.

With a project environment and `PYTHONPATH=src:.`, the following commands
check code generation and numerical parity without using a GPU.

```bash
CUDA_VISIBLE_DEVICES="" python dev/fvelikon/maps_codegen.py --tuning > tuned-resources.csv
CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 python -m pytest -q common/tests/test_maps_kernels.py
```

The timing runner now has 25 cases per stock workload and five per wide
workload. Use the same authorized, idle GPU for each comparison. Check
availability before each launch and export its full UUID in
`CUDA_VISIBLE_DEVICES`. The timing run reverses case order on pass two.
Inspect each report's `kernel_dispatch.autotune` for the actual choices.

```bash
python -m pytest -q common/tests/test_maps_kernels.py
python dev/fvelikon/maps_comparison.py --mode timing --workload maps_wide_4096 --out .cache/timing-wide
python dev/fvelikon/maps_comparison.py --mode timing --workload maps_routing_1024 \
  --case native-padded-indexed-skip0 --case gram-k2 --case tuned --case tuned-direct --out .cache/timing-stock
```

For NCU, use the repository image with counter access, setting `IMAGE` to
the tag from the build. The wrapper captures one phase after ten steps,
with only the output directory mounted writable. Run separately for
`native`, `active`, `tuned` and `tuned-direct`, for both `forward` and
`backward`. Save the reported output directory for each capture.

```bash
bash dev/fvelikon/maps_ncu.sh maps_wide_4096 active forward
```

Compare equal operations, including the native pointwise kernels when
the grouped GEMM fuses ReLU and dropout. Inspect achieved occupancy,
eligible warps, scoreboard stalls, tensor throughput and memory traffic.
Check the recorded winning tile in each run, since profiling overhead can
change the autotuner's choice. Use unprofiled phase times to judge speed.
