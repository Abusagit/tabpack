# California Housing · training memory

**Keep shape metadata as the default. Use `--reclaim-threshold 0.25` for permanent pruning.**
With ordinary gradients, this was the fastest configuration in the earlier storage study (82.19 s versus 87.53 s for the control). It reduced GPU memory entering the optimizer by 51.3% at epoch 60.
The experimental compact gradients saved another 6.0 MiB at that point and increased wall time. The current runner uses ordinary gradients. The compact-gradient and retained-mirror controls below are historical measurements.

## Results

All variants use compact checkpoints. Every row after the control uses shape metadata.
Memory is in MiB. GPU samples are from the third batch of epoch 60, with 33 of 64 candidates active.

| Configuration | Wall seconds, both passes | Mean seconds | Peak host RSS | GPU before optimizer | GPU after clearing gradients |
|---|---:|---:|---:|---:|---:|
| Stage 2 control | 88.23 / 86.82 | 87.53 | 2,898 | 378.1 | 315.4 |
| Shape metadata | 86.03 / 83.08 | 84.56 | 1,934 | 378.1 | 315.4 |
| + Compact gradients | 86.92 / 84.05 | 85.48 | 1,954 | 337.4 | 311.3 |
| + Reclaim slots | 81.32 / 83.05 | 82.19 | 1,902 | 184.3 | 152.5 |
| + Both options | 85.85 / 83.53 | 84.69 | 1,917 | 178.3 | 152.2 |

- **Stage 3** releases the padded CPU backbone after native initialization. Peak process RSS fell by 33.3% on average.
- **Stage 4** stores only active weight gradients. At epoch 60, dW shrank from 62.2 to 25.6 MiB with slots retained. Bias gradients stay dense. The tensor subclass requires eager, first-order training and an unchanged route during accumulation.
- **Stage 5** triggered eight layer rebuilds per run, after at least 25% of a layer's weight elements became permanently inactive. At epoch 60, parameters, optimizer state and work buffers together fell from 271.9 to 136.0 MiB. Reclaiming a slot prevents its reactivation.
- **Peak allocated GPU memory stayed at 569.8 MiB.** All runs reached it by epoch 3, before the first removal at epoch 18.

## Reducing the early peak

The separate epoch 3 profiles used both options and differed only in evaluation batch size.

| Phase peak (MiB) | 1,024 rows | 512 rows |
|---|---:|---:|
| Eval | 570.8 | 425.3 |
| Backward | 511.5 | 511.3 |
| Forward | 476.3 | 476.2 |
| Optimizer | 352.1 | 351.9 |

Changing `inference_batch_size` from 1024 to 512 lowered evaluation's peak to 425.3 MiB. Backward then set the peak at 511.3 MiB. Both checks had validation RMSE 0.501619 at epoch 3. This smaller evaluation batch was not tested for 60 epochs.

## Measurement

Two passes in reverse order on one shared RTX A4000. Wall time includes initialization, evaluation and checkpoint updates. Measurements include cache warmup and host scheduling noise. Small timing differences are inconclusive. GPU samples use PyTorch allocated bytes. Phase peaks come from two separate runs with synchronized memory profiling. Host RSS includes initialization and process overhead.

The shared runner used `common/configs/archive/california_diverse_768.json`, seed 42, BF16, batch 256, depths 1–4 and widths 32, 64, 128, 384 and 768. Each run trained for 60 epochs and 3,120 steps. All ten runs had identical sampled configurations, routing histories, epoch logs apart from elapsed time, 81 retained checkpoints and validation RMSE 0.44407281. Reloaded predictions were bitwise identical on 256 ensemble inputs and 64 inputs for a selection of four model IDs including a repeat.

## Run the current storage configuration

From the repository root, set `CUDA_VISIBLE_DEVICES` to an idle GPU. Use a fresh output directory for each run.
The example enables reclamation. Omit its flag for shape metadata alone. The current runner always skips inference masks when gradients are disabled.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/dev/pepilica/src"
.venv/bin/python -m dev.pepilica.scripts.active_variants \
  common/configs/archive/california_diverse_768.json \
  --variant active_grouped_first --fully-fused --reclaim-threshold 0.25 \
  --profile timing --epoch 3 --measure-epochs 3 21 35 45 55 60 --steps 0 \
  --out .cache/benchmarks/california-reclaim
```

For the study, an external wrapper sampled allocations before the optimizer and after gradient clearing and pinned CPU affinity to cores 32–35. The command above uses standard runner timing. Run separately with `--profile memory` to collect phase peaks.

## California Housing · active inputs, output and evaluation

**The combined run used 30.8% less peak GPU memory and took 11.3% less time on average.** Compact embeddings account for most of the savings. Adding the grouped head removed another 57.3 MiB from the full-run peak. Skipping evaluation masks helped once both padded boundaries were gone.

### Full training

| Configuration | Wall time per run (s) | Mean (s) | Peak GPU (MiB) | Models entering epoch 60 | Best ensemble validation RMSE |
|---|---:|---:|---:|---:|---:|
| Previous implementation | 81.86 / 81.53 | 81.69 | 569.8 | 33 | 0.444073 |
| 6 · Skip masks | 81.59 | 81.59 | 569.8 | 33 | 0.444073 |
| 6 + 7 · Compact embeddings | 73.66 | 73.66 | 451.4 | 32 | 0.444422 |
| 6 + 8 · Grouped head | 79.50 | 79.50 | 537.5 | 36 | 0.442688 |
| 6 + 7 + 8 · Combined | 72.26 / 72.60 | 72.43 | 394.1 | 34 | 0.441401 |

All variants used the same sampled candidates, data hashes and GPU. Numerical differences changed the pruning trajectory. Treat validation scores as a single-seed check and use epoch 3 for comparisons at identical workload. The runner reports validation RMSE. Test rows were used only for a checkpoint reload check.

### Epoch 3 at 64 active models

CUDA event times are medians across 52 training steps, averaged across the listed passes. Evaluation covers a full validation pass. The window includes work between the recorded phases.

| Configuration | Forward (ms) | Backward (ms) | Optimizer (ms) | Eval (ms) | Epoch window (s) |
|---|---:|---:|---:|---:|---:|
| Previous implementation | 2.00 | 3.83 | 18.29 | 23.76 | 1.315 |
| 6 · Skip masks | 2.01 | 3.85 | 18.47 | 24.34 | 1.328 |
| 6 + 7 · Compact embeddings | 1.31 | 2.00 | 18.45 | 15.63 | 1.189 |
| 6 + 8 · Grouped head | 1.88 | 3.77 | 18.33 | 22.65 | 1.307 |
| 6 + 7 + 8 · Combined | 1.19 | 1.95 | 18.49 | 14.20 | 1.182 |

Peak allocated GPU memory in MiB was measured separately in synchronized, three-epoch runs. The figures include memory already live when the phase began.

| Configuration | Forward | Backward | Optimizer | Eval |
|---|---:|---:|---:|---:|
| Previous implementation | 475.9 | 510.4 | 351.5 | 569.8 |
| 6 · Skip masks | 475.9 | 510.4 | 351.5 | 569.8 |
| 6 + 7 · Compact embeddings | 388.4 | 404.1 | 352.1 | 451.4 |
| 6 + 8 · Grouped head | 419.9 | 510.4 | 351.5 | 537.5 |
| 7 + 8 · Keep masks | 356.4 | 390.8 | 352.1 | 397.9 |
| 6 + 7 + 8 · Combined | 356.4 | 390.8 | 352.1 | 381.0 |

The original peak occurred in evaluation. With all three options, backward set the epoch 3 peak at 390.8 MiB. The full-run high-water mark rose to 394.1 MiB later in training. Optimizer allocation barely changed. At 17,280 hidden columns and 1,024 rows, one boolean ReLU mask occupies 16.875 MiB, exactly the observed evaluation difference between the last two rows.

### What changed

- **6** Automatic mask skipping keeps ReLU active without saving a mask when gradients are disabled. Mask-only routing and reloaded predictions were identical to the control.
- **7** `--compact-embeddings` writes 15,904 active input columns directly. Backward recomputes the cosine phases. In an isolated check at the sampled widths, the unique tensor storage saved for backward fell from 64.3 to 1.2 MiB.
- **8** `--grouped-head` predicts directly from the compact final hidden tensor. Its input gradient is compact too. Saved tensor storage for the head fell from 24.1 to 8.7 MiB. Both the embedding and head keep native parameters and optimizer state.

The isolated BF16 check used seeded random inputs, nonzero embedding scales and gradients for the 64 sampled shapes. Relative L2 errors were at most 1.5e-5 across outputs, input gradients and parameter gradients. The scalar head input gradient was bitwise identical. Floating-point reduction order differs, so exact training trajectories are not guaranteed.

### Reproduction

The baseline was a snapshot of the preceding working tree with compact checkpoints, metadata-only mirrors, dense weight gradients, fully fused epilogues and 25% permanent slot reclamation. All runs used the common runner on one RTX A4000 with PyTorch 2.15, Triton 3.9, BF16 and seed 42. The archived configuration uses training batches of 256 and evaluation batches of 1,024. Full runs trained for 60 epochs and 3,120 steps. Timings include setup, evaluation and checkpoint updates. CPU affinity was fixed to cores 32–35. The shared host and different pruning paths limit interpretation of small timing differences.

The table uses the warmed mask-only pass. The initial 95.51 s pass included a 16 s first epoch while the new Triton specializations were cold. Timing windows start after two training epochs. Memory runs and timings use separate processes.

Run from the repository root on an idle GPU. Use a fresh output path per run. Omit either compact boundary switch to disable that stage. Mask skipping is automatic. To reproduce the phase memory measurement, use `--profile memory --epoch 3 --measure-epochs 3 --steps 0` instead of the timing arguments.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/dev/pepilica/src"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dev.pepilica.scripts.active_variants \
  common/configs/archive/california_diverse_768.json \
  --variant active_grouped_first --fully-fused --reclaim-threshold 0.25 \
  --compact-embeddings --grouped-head \
  --profile timing --epoch 3 --measure-epochs 3 21 35 45 55 60 --steps 0 \
  --out .cache/benchmarks/california-compact-boundaries
```

## Cleanup verification

Both runs used the combined configuration above on the same RTX A4000
with one full warmup per version. The control was the uncommitted version
before cleanup, with ordinary gradients and inference mask skipping enabled.
The cleaned version infers batch size and skips those masks automatically.

| Full training | Before cleanup | After cleanup |
|---|---:|---:|
| Wall time (s) | 71.07 | 69.91 |
| Peak GPU allocated (MiB) | 394.06 | 394.06 |
| Peak GPU reserved (MiB) | 580 | 580 |
| Ensemble validation RMSE | 0.441401 | 0.441401 |

The two 3,120-step runs matched on data hashes, sampled hyperparameters,
routing changes and checkpoint counts (70 each). Predictions
after reload matched exactly for the sampled ensemble and repeated-ID checks.
One measured pair on a shared machine supports a regression check. More
repetitions would be needed to establish a speedup.

| Epoch 3 phase | Before (ms) | After (ms) | Peak allocated in both runs (MiB) |
|---|---:|---:|---:|
| Forward | 1.198 | 1.197 | 356.38 |
| Backward | 1.958 | 1.954 | 390.80 |
| Optimizer | 18.590 | 18.565 | 352.08 |
| Validation | 14.065 | 13.830 | 381.02 |

Training phase times are medians over 52 steps. Validation covers the
whole pass. Memory came from separate synchronized runs through epoch 3.
