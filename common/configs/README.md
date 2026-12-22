# Workload configuration reference

Start with a [base workload](synthetic_hetero_1024.json) or its [compiled preset](selected/synthetic_hetero_1024.json). Run from the repository root in the [CUDA environment](../README.md#0-environment).

```bash
python -m common.run common/configs/selected/synthetic_hetero_1024.json \
  --profile timing --num-steps 20 --wait 7 --warmup 3 --steps 10 --out .cache/grouped
```

[Data](#data-and-reproducibility) · [Synthetic data](#synthetic-data) · [Model](#model-and-optimizer) · [Training](#training-and-profiling) · [Compilation](#execution-and-compilation) · [Kernels](#kernel-layout) · [Combinations](#compatibility-rules)

These fields apply to `python -m common.run`. Defaults describe an omitted key. A required key must be present even when `null` is an allowed value. Use JSON booleans `true` and `false`. Numeric ranges describe usable inputs, including constraints imposed by sampling and training. Some invalid values fail only when used. Unrecognized top-level keys can be ignored, while unknown `kernels` keys raise an error.

## Data and reproducibility

| Top-level field | Values or range | Default | Effect |
|---|---|---|---|
| `name` | String | JSON filename without extension | Label in the default output path. |
| `dataset` | `synthetic`, `california-sklearn` or a dataset directory name | Required | Selects the loader. Keep this key even when providing an NPZ file. |
| `seed` | Integer, use 0–4294967295 across loaders | Required | Seeds model draws, training and applicable data generation, splits and preprocessing. The range is compatible with scikit-learn. |
| `width_seed` | Integer | Shared `seed` stream | Gives width sampling an independent random stream so changing widths preserves other draws. |
| `data_root` | Directory path | `data/`, then `.cache/data/` for raw data | Overrides the data root. Downloads and preprocessing caches use the first root. Relative paths start at the working directory. |
| `data` | Path to an NPZ file | Omitted | An existing file takes priority. A missing file falls back to `dataset`. Use keys such as `train.y` and `train.x_num` for `train`, `val` and `test`. Feature keys can be `x_num`, `x_bin` or `x_cat`. |
| `task_type` | `regression`, `binclass` or `null` | Inferred | For NPZ files, training labels drawn only from 0 and 1 imply binary classification. Otherwise the loader assumes regression. Also checks the task of a saved paper cache. |
| `cache_preprocessed` | Boolean | `true` | Reads and writes preprocessed raw datasets and NPZ inputs under `preprocessed/`. |
| `use_paper_cache` | Boolean | `true` | Checks for matching `.cache/*-paper` data before loading raw files. Independent of `cache_preprocessed`. |
| `synthetic` | Object | `{}` | Generator options for `dataset="synthetic"`. |

The TabReD download helper recognizes `cooking-time`, `delivery-eta`, `ecom-offers`, `homecredit-default`, `homesite-insurance`, `maps-routing`, `sberbank-housing` and `weather`. A compatible local dataset can also live under `<data_root>/tabred/<dataset>` or `<data_root>/<dataset>`.

## Synthetic data

Put these keys inside `synthetic`. For regression, use enough training examples to produce nonzero target variance.

| Field | Values or range | Default | Effect |
|---|---|---|---|
| `n_train` | Integer ≥ 1 | 65536 | Training rows. |
| `n_val` | Integer ≥ 1 | 8192 | Validation rows. |
| `n_test` | Integer ≥ 1 | 8192 | Test rows. |
| `n_num` | Integer ≥ 1 | 32 | Numerical features. The generator divides by the square root of this count. |
| `n_cat` | Integer ≥ 0 | 4 | Categorical features. Zero omits the categorical input. |
| `cardinality` | Integer ≥ 1 | 8 | Number of possible values per categorical feature. |
| `task` | `regression`, `binclass` | `regression` | Regression uses standardized targets and RMSE. Binary classification thresholds at the training median and uses log loss. |

## Model and optimizer

The runner samples one set of hyperparameters per member. A **positive pair** is a two-element array of finite numbers `[low, high]` with `0 < low ≤ high`. Sampling is uniform in log space. Use equal endpoints such as `[0.001, 0.001]` for a fixed value. Zero is invalid even for `weight_decay` because the sampler takes a logarithm.

| Top-level field | Values or range | Default | Effect |
|---|---|---|---|
| `n_models` | Integer ≥ 1 | Required | Number of candidate models trained together. |
| `widths` | Nonempty array of positive integers | Required | Draws one hidden width uniformly per member for all its blocks. Widths can repeat. |
| `depth_min` | Integer ≥ 1 | Required | Smallest number of backbone blocks, including the first projection. |
| `depth_max` | Integer ≥ `depth_min` | Required | Largest block count. Sampling includes both endpoints. |
| `dropout_max` | Number in [0, 1) | Required | Each member has a 50% chance of zero dropout. Otherwise it draws uniformly from zero to this maximum. |
| `embedding_dims` | Array of positive integers, `[]` or `null` | Disabled | A nonempty array enables cosine embeddings. Each member draws one width shared across its numerical features. The width includes the original value. |
| `init_scale` | Positive pair | Required with embeddings | Scale of the initial cosine embedding weights. Ignored without embeddings. |
| `adamw_lr` | Positive pair | Required | Learning rate for parameters updated by AdamW. |
| `muon_lr` | Positive pair | Required | Learning rate for matrices updated by Muon. |
| `weight_decay` | Positive pair | Required | Decoupled decay for parameters eligible for weight decay. |

## Training and profiling

| Top-level field | Values or range | Default | Effect |
|---|---|---|---|
| `batch_size` | Integer ≥ 1 | Required | Training examples per member per step. The final batch may be shorter. |
| `inference_batch_size` | Integer ≥ 1 | Required | Initial evaluation batch size and prediction batch size. |
| `max_epochs` | Integer ≥ 1 or `null` | `null` | Full-training epoch cap. With `null`, stopping depends on early stopping or another run limit. |
| `model_patience` | Integer ≥ 0 or `null` | Required | Consecutive unsuccessful validation updates a model tolerates. Zero stops on the first failure. `null` disables model early stopping. |
| `ensemble_patience` | Integer ≥ 0 or `null` | Required | Unsuccessful updates tolerated by the online ensemble. `null` disables its early stopping. |
| `max_ensemble_size` | Integer ≥ 1 or `null` | Required | Caps greedy selection without replacement. `null` allows all available models. |
| `profile_epoch` | Integer ≥ 1 | 3 | First training epoch to profile. Must fit within the run. `--epoch` overrides it. A step budget defaults to epoch 1. |
| `num_steps` | Integer ≥ 1 or `null` | `null` | Limits optimizer steps or inference batches. `--num-steps` takes precedence. |
| `num_threads` | Integer ≥ 1 | 2 | CPU threads used by PyTorch. |

Use `--profile none` for an unprofiled full run. Without a step budget or an epoch override, keep at least one of `max_epochs`, `model_patience` and `ensemble_patience` non-null. The default timing mode limits training to the requested profiling window. Inference trains for one epoch unless `--max-epochs` overrides it.

## Execution and compilation

| Top-level field | Values or range | Default | Effect |
|---|---|---|---|
| `autocast` | `"bfloat16"` or `null` | `"bfloat16"` | Enables BF16 automatic mixed precision. `null` disables autocast. |
| `autocast_dtype` | `"bfloat16"` or `null` | Same as `autocast` | Legacy alias used only if `autocast` is absent. |
| `forward_impl` | `indexed`, `dense` | `indexed` | Indexed routing runs each block only for participating members. Dense routing computes all members and masks unused outputs. |
| `muon_skip_zero_updates` | Boolean | `false` | Skips all-zero member updates in Newton–Schulz. Checking can synchronize the GPU and compacted updates may use a fallback. |
| `use_cublas_muon` | Boolean | Omitted | Legacy switch. Defaults to native when no backend is specified. If supplied, it must agree with the selected Muon backend, including `kernels.first.muon` for hidden-only grouping. |
| `compile_model` | Boolean | `false` | Applies `torch.compile` to the model forward. Compact routing and its custom autograd remain outside Dynamo. |
| `compile_model_numerical_embeddings` | Boolean | `false` | Compiles the numerical embedding module separately. Requires embeddings. |
| `compile_model_first_block` | Boolean | `false` | Compiles the first backbone block separately. Unavailable with grouped first layers. |
| `compile_optimizer_muon_newton_schulz` | Boolean | `false` | Compiles the PyTorch Newton–Schulz implementation for native or Torch Muon. |
| `kernels` | Object or `null` | Omitted | Per-run training backend settings. Omit for the original behavior. An explicit `{}` selects padded defaults and respects `use_cublas_muon`. |

## Kernel layout

Put these keys directly inside `kernels`. Only fields listed for the chosen layout are accepted.

| Field | Values | Default | Effect |
|---|---|---|---|
| `layout` | `padded`, `active_hidden`, `active_grouped_first` | `padded` | Keep padded parameters throughout, group hidden blocks only, or group the first projection and hidden blocks together. |
| `compile_gather` | Boolean | `false` | Compiles indexing of features and targets separately from the forward. Requires training data on CUDA. |
| `dynamic_pack` | Boolean | `false` | Requests dynamic shapes for the forward and compiled gather as members leave. Requires `compile_model=true`. With `false`, PyTorch chooses when to specialize. |

### Padded linear layers

These fields apply to `layout="padded"`. The **linear choices** are `native` for PyTorch, `triton` for prefix-sum tile scheduling, and `coo_row`, `coo_z` or `coo_hilbert` for explicit tile coordinates in row, Z or Hilbert order.

| Field | Values | Default | Effect |
|---|---|---|---|
| `linear` | Linear choices | `native` | Sets all projections unless overridden by role. |
| `first_linear` | Linear choices | Inherits `linear` | Input projection only. |
| `hidden_linear` | Linear choices | Inherits `linear` | Hidden-to-hidden projections only. |
| `output_linear` | Linear choices | Inherits `linear` | Prediction head only. |

### Padded Muon

Place these fields in `kernels` for `padded` or in `kernels.first` for `active_hidden`.

| Field | Values | Default | Effect |
|---|---|---|---|
| `muon` | `padded`, `torch`, `triton`, `cublas` | `padded` | Native PyTorch, Torch with automatic Gram selection, Triton, or the grouped cuBLAS backend. |
| `newton_schulz` | `standard`, `auto_gram` | `standard` | Standard iteration or automatic selection of Gram when its estimated operation count is lower. Torch requires `auto_gram`. Triton supports both. Native and cuBLAS require `standard`. |
| `ns_cuda_graph` | Boolean | `false` | With Triton, captures and replays the selected Newton–Schulz path, including the standard path. |
| `gram_cuda_graph` | Boolean | `false` | With Triton and `auto_gram`, replays only the Gram path. The standard path runs without replay. |
| `cublas_bx` | `auto`, `grouped`, `lt` | `auto` | cuBLAS only. Controls the rectangular B×X product. `auto` tries Lt on wide inputs. `lt` requests Lt for rectangular inputs. An unavailable Lt plan falls back to grouped GEMM. |

### Grouped layers

Both active layouts accept these settings directly in `kernels`, except `first`, which is specific to `active_hidden`. An **epilogue** controls how much work is fused into the linear kernel. `separate` runs activation and dropout separately, `relu` fuses ReLU, and `relu_dropout` fuses both. Dropout probabilities still come from `dropout_max`.

| Field | Values | Default | Effect |
|---|---|---|---|
| `first` | Object | `{}` | For `active_hidden` only. Accepts `linear` for the first projection and the five padded Muon fields above. The three role overrides are unavailable here. |
| `square_epilogue` | `separate`, `relu`, `relu_dropout` | `separate` | Fusion for square hidden blocks. |
| `backbone_tile` | 32, 64, 128 | 64 | Base tile size for grouped linear products. |
| `backbone_warps` | 4, 8 | 4 | Number of warps per Triton program for the configured grouped product. |
| `backbone_autotune` | Boolean | `false` | Benchmarks forward, input gradient and weight gradient separately on full training batches. Caches winners per plan. Other batch sizes use the configured kernel. |

### Grouped first projection

Only `layout="active_grouped_first"` accepts the following keys, directly inside `kernels`.

| Field | Values | Default | Effect |
|---|---|---|---|
| `rectangular_epilogue` | `separate`, `relu`, `relu_dropout` | `separate` | Fusion for the first projection. Keep `separate` when every member has equal input and output widths. |
| `newton_schulz_algorithm` | `standard`, `gram` | `standard` | Selects the grouped first-layer optimizer algorithm explicitly. This layout uses `gram` instead of the padded `auto_gram` option. |
| `gram_split_k` | 1, 2, 4 | 1 | Partitions the Gram product's reduction dimension. One uses a single product. Two or four require temporary storage for partial results. |
| `first_optimizer_tile` | 32, 64 | 64 | Tile size for the first-layer optimizer matrix products, independent of `backbone_tile`. |
| `direct_input` | Boolean | `false` | Reads the member-major input directly. Requires a rectangular first layer without numerical embeddings. |

## Compatibility rules

- Use the default CLI variant with an explicit `kernels` object. For the compiled native baseline, run a base file with `--variant compiled`. That variant turns on both model and optimizer compilation. Omit `kernels` for `--mode infer`.
- Choose whole-model compilation or partial compilation. The two partial flags can be combined. Compilation requires PyTorch 2.12 or newer.
- Disable `compile_optimizer_muon_newton_schulz` for Triton, cuBLAS and `active_grouped_first`. Enable at most one replay flag.
- Grouped cuBLAS needs CUDA 12.5 or newer and build tools for the bundled extension. Tall matrices fall back to native. Remove any conflicting `"use_cublas_muon": false` when choosing cuBLAS.
- Active layouts require CUDA, BF16, `forward_impl="indexed"`, `muon_skip_zero_updates=false` and a full initial pack with explicit per-member hyperparameters. The common runner builds that pack. Native `--layer-timings` cannot observe the active backbone.

## Examples

Replace the entire `kernels` object when switching layouts. For a compiled Maps run with Torch Gram and compiled gathering, add these fields to [Maps](maps_routing.json).

```json
{
  "compile_model": true,
  "compile_optimizer_muon_newton_schulz": true,
  "kernels": {
    "muon": "torch",
    "newton_schulz": "auto_gram",
    "compile_gather": true
  }
}
```

For grouped hidden layers with a Triton input projection and native Muon, use this object as the value of `kernels`.

```json
{
  "layout": "active_hidden",
  "first": {"linear": "triton"},
  "square_epilogue": "relu_dropout",
  "backbone_autotune": true
}
```

For complete grouped first-layer examples, see [HomeCredit 1024 with embeddings](selected/homecredit_1024.json) and [Maps 1024 with direct input](selected/maps_routing_1024.json). The [runner](../run.py), [data loader](../data.py) and [kernel parser](../../src/tabpackage/_kernels/config.py) define how these settings are used.
