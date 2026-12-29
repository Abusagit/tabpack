# Active fixed-slot TabPack

`ActiveFixedSlotMLP` trains mixed-width, mixed-depth ensembles on CUDA with
Triton. A layer stores one matrix for each candidate that owns it. Each
batch uses only the active columns, shaped `[batch, sum(active widths)]`.
Changing the ensemble reroutes work through the same model.

| Variant | Grouped operations |
|---|---|
| `active_grouped_first` (default) | Input projection and hidden layers, with optional compact embeddings and output head |
| `active_square_matrices_only` | Square hidden layers. TabPack handles the first block and head. |
| `native` | Unmodified TabPack control |

## Run

From the repository root, select an idle GPU and a fresh output directory.
The wrapper delegates training, data loading and profiling to `common.run`.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/dev/pepilica/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m dev.pepilica.scripts.active_variants \
  common/configs/archive/california_diverse_768.json \
  --fully-fused --compact-embeddings --grouped-head --reclaim-threshold 0.25 \
  --profile none --out .cache/runs/california-active
```

The default uses separate activation and dropout. `--fully-fused` fuses
ReLU and dropout into the input and hidden GEMMs. Compact embeddings and
the grouped head have independent switches. Reclamation permanently
removes pruned slots. Omit its threshold to retain them.

For Maps-routing, use `common/configs/maps_routing.json` and omit
`--compact-embeddings`. The grouped first layer reads features directly
by default when it is rectangular, input widths match and there are no
numerical embeddings. Use `--no-direct-input` to benchmark column packing.

**Checkpoints** — During compact training, the live model's `state_dict()`
omits grouped weights and biases. Use the returned artifact's
`load_model_state_dicts()` or `make_predictor()` for complete weights.
Use `--padded-checkpoints` for native CPU checkpoint storage.

## Tests

With the same environment, run the [CUDA correctness suite](tests/).

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest -c dev/pepilica/pytest.ini dev/pepilica/tests
```

See [implementation and options](docs/implementation.md) for routing,
optimizer and profiling details, and [California memory results](docs/california-memory.md)
for measurements and reproduction commands.
