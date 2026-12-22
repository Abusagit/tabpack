# TabPack module implementations

## 1. Linear layers (`LinearPack`)

Used for the first backbone layer, intermediate layers and output head.

| Implementation | `LinearCases` | Storage | GEMM scheduling | Source file |
|---|---|---|---|---|
| `LinearPack` | `Original` | Padded | PyTorch BMM | [nn.py](../../src/tabpackage/nn.py) |
| `TritonGroupedLinearPack` | `Triton` | Padded | Prefix sums | [triton_linear_pack.py](custom/triton_linear_pack.py) |
| `TritonCOOLinearPack` | `COO` | Padded | Explicit tile coordinates | [triton_linear_coo.py](custom/triton_linear_coo.py) |
| `TritonCOOLinearPackZ` | `COOZ` | Padded | Morton Z-order | [triton_linear_coo.py](custom/triton_linear_coo.py) |
| `TritonCOOLinearPackHilbert` | `COOHilbert` | Padded | Hilbert curve | [triton_linear_coo.py](custom/triton_linear_coo.py) |
| `CompactGroupedLinearPack` | `CompactTriton` | Ragged | Prefix sums and matrix offsets | [compact_linear_pack.py](custom/compact_linear_pack.py) |

The last implementation also supports compact indexed GEMMs for backbones of varying depth.

## 2. Cosine embeddings (`CosineEmbeddingsPack`)

| Implementation | Parameters | Output activations | Source file |
|---|---|---|---|
| `CosineEmbeddingsPack` | Padded | Interleaved padding | [nn.py](../../src/tabpackage/nn.py) |
| `TritonCosineEmbeddingsPack` | Padded | Valid prefix, trailing padding | [triton_cosine_embeddings.py](custom/triton_cosine_embeddings.py) |
| `CompactCosineEmbeddingsPack` | Ragged | Ragged | [compact_cosine_embeddings.py](custom/compact_cosine_embeddings.py) |

The benchmark's `CosineCases.Original`, `Triton` and `CompactTriton` select these three implementations respectively.

## 3. Optimizer (`MuonAdamWPack`)

| `MuonCases` | Implementation | Orthogonalization | Storage | Source file |
|---|---|---|---|---|
| `Original` | `MuonAdamWPack` | PyTorch Newton–Schulz | Padded | [optim.py](../../src/tabpackage/optim.py) |
| `TorchGram` | `TorchGramMuonAdamWPack` | PyTorch Gram | Padded | [torch_gram_muon.py](custom/torch_gram_muon.py) |
| `Triton` | `TritonMuonAdamWPack` | Triton Newton–Schulz | Padded | [triton_muon.py](custom/triton_muon.py) |
| `Gram` | `TritonMuonAdamWPack` | Triton Gram | Padded | [triton_muon.py](custom/triton_muon.py) |
| `GramGraph` | `TritonMuonAdamWPack` | Triton Gram + CUDA Graph | Padded | [triton_muon.py](custom/triton_muon.py) |
| `CompactTriton` | `CompactMuonPack` | Triton Newton–Schulz | Ragged | [compact_optim.py](custom/compact_optim.py) |
| `CompactGram` | `CompactMuonPack` | Triton Gram | Ragged | [compact_optim.py](custom/compact_optim.py) |
| `CompactGramGraph` | `CompactMuonPack` | Triton Gram + CUDA Graph | Ragged | [compact_optim.py](custom/compact_optim.py) |

`TritonMuonAdamWPack` inherits the stock optimizer updates. `CompactMuonPack` also implements fused Triton Muon and AdamW updates for ragged parameters.

## 4. Backbone (`MLPBackbonePack`)

| Implementation | Description | Source file |
|---|---|---|
| `MLPBackbonePack` | Original backbone with rectangular activation tensors | [nn.py](../../src/tabpackage/nn.py) |
| `CompactMLPBackbonePack` | Passes ragged activations between linear layers, ReLU and dropout | [compact_backbone.py](custom/compact_backbone.py) |

The compact backbone uses `DropoutData` for dropout and `MergeData` for routing models of different depths.

## 5. Model (`TabPack`)

These classes assemble the implementations above.

| Implementation | Purpose | Source file |
|---|---|---|
| `TabPack` | Original model | [nn.py](../../src/tabpackage/nn.py) |
| `ExperimentalTabPack` | Assembles experimental modules and configures their layouts | [experimental_tabpack.py](custom/experimental_tabpack.py) |

## 6. Shared implementation classes

| Class | Purpose | Source file |
|---|---|---|
| `MatrixLayout` | Matrix dimensions, strides and offsets | [kernels/compact_layout.py](custom/kernels/compact_layout.py) |
| `CompactActivation` | Ragged activation tensor and its layout | [kernels/compact_layout.py](custom/kernels/compact_layout.py) |
| `CompactParameterModule` | Parameter layout management | [compact_parameters.py](custom/compact_parameters.py) |
| `CompactGemm` | Ragged grouped GEMM launcher | [kernels/grouped_gemm.py](custom/kernels/grouped_gemm.py) |
| `NewtonSchulz` | Padded grouped Triton orthogonalization | [kernels/newton_schulz.py](custom/kernels/newton_schulz.py) |
| `GramNewtonSchulz` | Padded grouped Gram orthogonalization | [kernels/gram_newton_schulz.py](custom/kernels/gram_newton_schulz.py) |
| `ReplayGram` | CUDA Graph replay | [kernels/gram_newton_schulz.py](custom/kernels/gram_newton_schulz.py) |
| `CompactNewtonSchulz` | Ragged standard and Gram orthogonalization | [kernels/compact_muon.py](custom/kernels/compact_muon.py) |

**Current benchmark**

The [benchmark script](scripts/run_benchmark.py) defines six linear variants and eight Muon variants. Nine combinations are selected in `CASE_CONFIGS` by default.
