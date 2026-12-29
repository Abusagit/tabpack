# Active fixed-slot implementation

## Layout and execution

`src/tabpack_experimental/active_fixed_slot.py` owns the MLP, square kernels
and repacking. Hidden depths count blocks after the input projection.
For depths `[2, 0, 1]`, square block 0 stores candidates 0 and 2, and
block 1 stores only candidate 0. Active members without a given block
carry their activations through it unchanged.

The adapter uses one MLP across training, short final batches and validation.
Forward, pack and unpack infer batch size from tensors. Each block caches
plans by batch size, active IDs, participating IDs, device, tile size and input layout.
The optional constructor batch supplies the default for explicit
`prepare(active, batch=...)` calls. Repacking selects or reorders columns.
A newly active member needs fresh inputs.

`grouped_mlp_block.py` shares activation, dropout and backward handling
between square and rectangular blocks. `fixed_slot_matrix.py` builds
rectangular descriptors and `grouped_gemm.py` implements grouped GEMM.
Activations use global candidate IDs. Parameters, dense gradients and
optimizer state use layer-local slots.

Backward replays dropout and passes gradients through skipped columns in
the same kernel. When both weights and biases require gradients, square
and rectangular blocks compute dW and db together. Only the first input
tile sums the bias gradient for each output. Unused gradient slots are
zeroed before returning dense gradients to autograd.

ReLU skips its derivative mask automatically under `no_grad` or
`inference_mode`. Calling `eval()` with gradients enabled still saves it.

## Optional computation paths

| Option | Effect |
|---|---|
| `--square-epilogue` | Set `separate` (default), `relu` or `relu_dropout` for hidden blocks in either active variant. |
| `--rectangular-epilogue` | Same choices for the grouped first projection. |
| `--fully-fused` | Set both epilogues to `relu_dropout`. |
| `--compact-embeddings` | Write cosine embeddings and one-hot features directly into active columns. Recompute phases in backward. Requires `CosineEmbeddingsPack`. |
| `--direct-input` / `--no-direct-input` | Require direct reads from `[members, batch, features]` or force column packing. The default selects direct reads for grouped rectangular projections with uniform input widths and no numerical embeddings. |
| `--grouped-head` | Read compact hidden features and return compact input gradients. Only predictions use `[models, batch, outputs]`. Best suited to small outputs. |
| `--cached-head-tiles` | With `--grouped-head`, cache one (member, local tile) pair per valid tile for weight and bias gradients. The default grid spans the maximum width and exits early for unused tiles. Both schedules reduce bias only on tile zero. |

All options except the square epilogue require `active_grouped_first`.
Direct input keeps one-hot encoding, feature concatenation and the precision
cast. The first projection and dW read local member rows, and dX uses the
same layout. Hidden activations stay batch-major. `backend.json` records
the effective `direct_input` setting and the number of direct calls.

The compact input and head kernels in `compact_embeddings.py` and
`grouped_head.py` use CUDA autocast. Embedding and head parameters,
gradients and optimizer states retain native shapes. FP32 evaluation
and repeated indices use per-member PyTorch operations. Rounding
differences can affect candidate pruning.

## Optimizer and pruning

`grouped_fixed_optimizer.py` and `rectangular_fixed_optimizer.py` run
Muon for matrices and AdamW for biases with per-member hyperparameters.
Both compute FP32 norm partials from BF16-rounded updates during
preparation. The adapter validates gradients and prepares all routes
before stepping the native optimizer. An exception during execution
can still leave a partial update.

The grouped first layer defaults to standard Newton–Schulz with a
single K partition and tile size 64. Try `--newton-schulz-algorithm gram`
for the Gram recurrence, `--gram-split-k 2` or `4` for an FP32 partial
reduction, or `--first-optimizer-tile 32` for smaller tiles.
For standalone use, pass `block.parameter_shapes` to the optimizer and
map active owners through `block.slot_index`.

By default, pruning retains slots. `--reclaim-threshold 0.25` rebuilds
a layer when at least 25% of its weight elements belong to permanently
removed candidates. The threshold must lie in (0, 1]. `reclaim.py`
preserves surviving weights, model IDs, hyperparameters, momentum,
moments and step counters. Clear gradients before reclamation. Removed
slots cannot be reactivated. Temporary evaluation subsets never trigger it.

## Integration and checkpoints

`scripts/active_variants.py` parses options and records metadata.
`scripts/active_integration.py` scopes changes to the common runner and
TabPack training hooks to one invocation. These process-wide hooks assume
one training run at a time. `tabpack_adapter.py` connects the native
pack to the MLP and optimizers. `transfers.py` converts activation layouts.
Feature plans build numerical tile IDs from the temporary column list.
The cache keeps the device indices and drops the Python list.

Both active variants release padded CPU backbone copies after initialization.
`compact_checkpoints.py` retains one independent CPU tensor for each
required (model ID, step), including ensemble selections from earlier
steps. Adjacent requested slots share a weight transfer and a bias
transfer. Both read directly from parameter storage, so partial snapshots
need no temporary GPU buffer. The integration relies on TabPack supplying best and latest
checkpoints in that order, and best alone at finalization.

The live model's state dictionary omits grouped parameters. The trained
artifact reconstructs requested native rows in order, including repeats,
through `load_model_state_dicts()` and `make_predictor()`. Unused padding
is zero. The resulting native predictor uses padded weights.
`--padded-checkpoints` retains CPU mirrors and native snapshots instead.

Standalone adapters keep native state dictionaries. Calling
`ActiveTabPackBackend.remove()` restores a native CPU model. Build a new
optimizer before resuming native training. Older standalone checkpoints
with slots for every candidate need remapping for mixed depths.

## Profiling

Use the environment in the [README](../README.md). Training uses
`common.run` and `common.profiling` with compilation disabled for the
active variants. Use the native variant for inference and per-layer timings.
`benchmark.py` supplies a trace summary hook.

`scripts/benchmark_active_comparison.py` schedules sequential runs on
one GPU. The default measurement epochs are 3 and 21. Change them with
`--epochs`. Multi-epoch windows require training through the last selected
epoch. They are incompatible with step budgets and stopping after profiling.

```bash
.venv/bin/python -m dev.pepilica.scripts.benchmark_active_comparison \
  --gpu 0 --config common/configs/maps_routing.json \
  --variants native active_square_matrices_only active_grouped_first \
  --out .cache/benchmarks/maps-active --dry-run
```
