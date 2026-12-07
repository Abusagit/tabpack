# Where heterogeneity costs time in TabPack

This document lists every place where packing members with *different* hyperparameters
(width, depth, dropout, embedding size, learning rate, weight decay) costs time or memory
compared with a homogeneous batched MLP. It is organised by phase. Severity: **H** high /
**M** medium / **L** low.

> **Line numbers** refer to files in `src/tabpackage/` and are valid for commit
> `COMMIT_ID` (branch `common_logic`). They were all re-checked against that code; after
> later changes to the library, search for the quoted function names instead.

Measure any of these yourself with `python -m common.run CONFIG --profile timing|torch|nvtx`
(see `common/README.md`). The phase names below are the ones the profiler reports.

## 0. The root cause: one global padded layout

- `_infer_model_shape_kwargs` (`_training.py:1856`) sets `max_d_block`, `max_n_blocks` and
  `max_d_embedding` to the maximum over **all** `n_models` sampled hyperparameter sets,
  including members that haven't started yet.
- `LinearPack` (`nn.py:598`) stores `weight: (P, max_out, max_in)`. Each member's real
  `in/out_features` are kept only as buffer vectors.
- `MLPBackbonePack` (`nn.py:996`) always creates `max_n_blocks` blocks, each
  `LinearPack → activation → DropoutPack`. Depth is a per-member `n_blocks` buffer.
- Numerical embeddings are `(P, F, max_d_emb)`, so the first block's input is
  `F·max_d_emb + Σcard` wide even for members with small embeddings.
- `ModulePack.remove` (`nn.py:411`) only drops rows along the pack dimension. **The padded
  shapes never shrink**, so as wide members finish, the share of padding *grows*.

Everything below follows from this layout. A member with width `dᵢ` costs as much as one
with width `max_d`.

## 1. Forward (`forward` phase, plus `gather`)

| Sev | Where | What | Why it costs |
|---|---|---|---|
| **H** | `nn.py:806-808` `LinearPack.forward` | `bmm`/`baddbmm` on `(P,B,max_in)×(P,max_in,max_out)` | FLOPs ∝ `P·max_in·max_out` instead of `Σ inᵢ·outᵢ`. With 99×64 + 1×1024 this is about 45× more than needed. The weight is also cast to BF16 at full padded size on every call. |
| M | `nn.py:810-815` | output mask: `arange`, compare, `to`, `mul` | About 4 extra kernels per layer, an extra pass over activations, and a mask saved for backward. Skipped only if all widths are equal. |
| M | `nn.py:897-901` `DropoutPack` with per-member `p` | `empty_like().bernoulli_(p_keep)`, `div_`, `mul` | Not fused like `F.dropout`. The mask is materialised, and it still runs for members with `p=0` (half of them under the default sampler). |
| **H** | `nn.py:1272-1288` `_forward_dense` (default `forward_impl`, used by sklearn) | every block runs for every member, then `torch.where(i < n_blocks)` | Shallow members still pay for `max_n_blocks` blocks, about 37% waste for uniform depth 1–4. There is one extra `where` per block and autograd keeps both branches. |
| M-H | `nn.py:1375` `_forward_indexed` | per block: `index_select` of active members, `_get_tensor_pack` gathers of weight, bias, p and out_features (`nn.py:147`), then `index_copy` | Fixes the depth waste but copies parameter slices every step and adds launches: 117 kernels for forward+backward vs 36 for the compact backend. Slower than dense in eager mode on small models. |
| L | `nn.py:1324` | `.tolist()` when the active-index cache is rebuilt | Host sync after every pack change, and on every call with `pack_idx`. |
| M | `nn.py:1627` `CosineEmbeddingsPack` and the embeddings base class | masked params, `addcmul`, `cos`, `cat` on `(P,B,F,max_d_emb)` | The padded output also pads the first block's K dimension. The `cat` is a full copy. |
| M | `nn.py:1836` `_OneHotEncoding` | Python loop of `one_hot` per categorical feature, then `cat` | In training `x_cat` is `(P,B,n_cat)`, so the one-hot is built P times. On Homecredit `cat` + `scatter_` take about 5.6 ms per batch. |
| **H** | `_training.py:2669-2672` (`gather` phase) | `v[batch_idx]` with a per-member `(P,B)` index | P·B rows are copied every step: about 16.7 ms per batch on Maps, **more than the whole forward**. It also makes the input 3-D, which disables the shared-input expand fast path (`nn.py:2047`, `2106`). This isn't strictly caused by heterogeneity, but it's the largest single item. |

## 2. Backward (`backward` phase)

- **H: padded GEMM backward.** `dX` and `dW` of every padded `bmm` run at full padded size,
  about 2× the forward waste. With dense depth, inactive blocks also run a full backward
  that produces zeros.
- **M: mask backward.** The out-feature mask, the dropout mask and the embedding parameter
  masks each add elementwise kernels over padded tensors.
- **M: indexed depth.** The backward of `index_select` on parameters is an `index_add` into a
  zero-filled full-size gradient for every block. The backward of `index_copy` adds gathers.
- **L-M:** the backward of the dense-depth `where` produces gradients for both branches.

## 3. Optimizer (`optimizer` phase): the dominant phase, 62–74% of GPU kernel time

| Sev | Where | What |
|---|---|---|
| **H** | `optim.py:464` `_zeropower_via_newtonschulz5`, called from `_step_muon` (`optim.py:682`) | 5 Newton–Schulz iterations (`X@Xᵀ` + 2×`baddbmm`) on the **padded** `(P,max_out,max_in)` update. Cost ∝ `P·max_d³` instead of `Σdᵢ³`. It runs once per block group with no batching across blocks, and still runs for blocks deeper than a member's depth, where the update is all zeros. |
| M | `optim.py:730-740` `muon_skip_zero_updates=True` | `torch.nonzero` gives a host sync per Muon group per step, plus dynamic shapes. It is off by default; Ivan's benchmark measures whether it pays off. |
| M-H | `optim.py:776-846` `_step_adamw` | Python loop over parameters with no foreach or fused path: about 10–12 kernels per parameter. Per-member tensor hyperparameters add more: `beta**step` tensors when replacement is on, `grad.square()` temporaries, and `(exp_avg/denom).mul_()` allocating instead of an in-place `addcdiv_` (`optim.py:846`). This part is launch-bound. |
| M | all optimizer state | `exp_avg`, `exp_avg_sq` and the Muon momentum have full padded size, and weight decay and updates touch the padding too. Memory bandwidth ∝ padded size. |
| L-M | `compile_muon_newton_schulz` (`optim.py:601-611`) | fullgraph compile, which recompiles when the pack size changes after `remove`. |

## 4. Once per epoch (`eval` phase plus the epoch glue; profile with `--steps 0`)

- **M** `_evaluate` (`_training.py:399`): the same padded dense forward. With
  `aux_device='cpu'`, every batch does `.to(aux_device)`, which is a sync.
- **M** `update_training_state` (`_training.py:755`) calls `copy.deepcopy` on the whole latest
  checkpoint, including the padded state dict (`:766`, `:786`), and has a `nonzero` sync
  (`:811`). `rebuild_checkpoint_store` (`:621`) deep-copies and moves padded state dicts every
  epoch.
- **M** `greedy_ensemble` (`ensemble.py:95`): a Python loop with a sync in every iteration
  (`nonzero` at `:222`, `.item()` at `:252`), plus `.item()` in the ensemble score function (`_training.py:1300`).
- **M** `pack_remove`/`pack_replace` (`_training.py:825`, `:861`): `torch.unique`, reallocation
  of every parameter and slicing of all optimizer state. New parameter identities invalidate
  compile caches: a compiled native run produced 31 graphs and hit the recompile limit.
- **L** `metrics.py` is fully vectorised. ROC-AUC sorts P×N values.

The train step itself has **no per-step host sync**. Batch losses are stacked and synced
once per epoch.

## 5. What the existing experimental backends target (`dev/pepilica/src/tabpack_experimental`)

| Backend | Targets | Result so far |
|---|---|---|
| `ragged.py` + `ragged_linear.py`: Triton grouped GEMM (forward, dX, dW) over real widths | §1/§2 padded GEMM | 0.75× on Churn (slower): pack/unpack at every layer cancels the savings at small widths |
| `ragged_muon.py` + `matrix_gemm.py`: Newton–Schulz on real matrix sizes | §3 padded NS | about 1.12× on Churn |
| `compact_mlp.py` / `compact_backbone.py`: batch-major `[B, Σwidths]`, fused dropout and GEMM+bias+ReLU | §1/§2 padding, depth `where`, dropout | hidden stack alone 3.6–45× faster under CUDA graphs; end to end slower because the layout changes trigger Triton recompiles |
| `active_fixed_slot.py`: fixed parameter slots, activations only for active members | dead slots after members stop, recompiles | small gain while all members are active |
| `grouped_fixed_optimizer.py`: grouped Muon/AdamW, one Triton launch per kernel type | §3 (NS + AdamW loop) | California full training 138 s → 79 s (1.74×); Maps optimizer 35.8 → 19–21.5 ms |
| `bucketed.py`: one pack per width bucket | padding | older control experiment; trades padding for more per-bucket launches |

The Nov 10 meeting conclusion matches these numbers. Kernel speedups only show up end to
end on **wide and diverse** configs (Maps, `*_1024` configs). On narrow, uniform configs the
optimizer and the gather dominate.

## 6. Measured numbers (from dev/pepilica/docs, RTX A4000, batch 1024, ms per step)

| Run | gather | forward | backward | optimizer |
|---|---|---|---|---|
| Maps native, uniform width 384 | ~16.7 | ~10.6 | ~9.6 | ~20.6 |
| Maps native, mixed widths 64–512 | ~16.7 | ~13.6 | ~13.0 | ~35.8 |
| California, 64 members, widths 32–512 (epoch 3) | — | 4.1 | 6.3 | 29.7 (74% of kernel time) |

Mixed widths add about +15 ms to the optimizer, +3 ms to forward and +3.4 ms to backward
compared with uniform 384. End to end, Maps takes 308 s with uniform 384 native, 431 s
with mixed native and 314 s with compact fixed-slot mixed.

### H100 numbers (`common.run --profile timing`, 2026-11-16)

Setup: `synthetic_hetero_1024` (64 members, 262k×64 numeric + 4 categorical features,
batch 1024, depth 1–4), epoch 2, median of 100 steps, ms per step, BF16 autocast, inside
`tabpack:cu132`. Only the width choices differ between rows.

| widths | gather | forward | backward | optimizer | step total | peak MiB |
|---|---|---|---|---|---|---|
| mixed {64,128,256,512,1024} | 0.05 | 4.77 | 4.78 | **16.86** | 26.5 | 4263 |
| uniform 1024 | 0.05 | 4.86 | 4.79 | 17.00 | 26.7 | 4265 |
| uniform 256 | 0.08 | 2.14 | 1.92 | 2.92 | 7.2 | 1024 |

- **A mixed pack costs exactly as much as an all-1024 pack.** Every phase and the peak
  memory match: the padded layout (§0) makes the narrow members free riders on the widest
  member's cost.
- The real work in the mixed pack is about 27% of the padded GEMM work (mean d² over the
  width choices compared with 1024²) and about 23% of the padded Newton–Schulz work (d³).
  So a perfect ragged implementation has about **4× headroom** on forward, backward and
  optimizer for this config.
- The optimizer is 64% of the step, even on H100.
- The gather is negligible here (0.05 ms) because the synthetic table is narrow and
  resident on the GPU. On Maps or Homecredit it was 10–17 ms per step on an A4000, so
  re-measure it on real data.

Reproduce with `python -m common.run <config with widths changed> --profile timing --epoch 2 --steps 100`.

## 7. Where to work first (ranked)

1. **Optimizer** (§3): grouped or ragged Newton–Schulz over real shapes, skipping
   blocks deeper than each member's depth, plus a foreach or fused AdamW over the pack.
   This is the biggest share everywhere.
2. **Batch gather** (§1, `gather`): a shared batch for all members, or a fused
   index-gather that feeds the first layer directly. It costs as much as the forward.
3. **Padded GEMMs at width ≥ 1024 with skewed widths** (§1/§2): ragged or
   block-diagonal kernels (Тима's and Сева's). Evaluate them on `maps_routing_1024` /
   `synthetic_hetero_1024`, not on narrow configs.
4. **Depth**: skip inactive blocks without the indexed path's parameter copies.
5. **Fused per-member dropout and the output mask.**
6. **Epoch glue** (§4): deepcopy checkpoints, greedy-ensemble syncs, pack reallocation.
   This is small per epoch but adds up on short epochs.
