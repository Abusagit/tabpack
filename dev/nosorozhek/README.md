# Some profiling is currently going on here

## Directory Structure

- `custom/`: contains custom tuned modules, packs, optimizers, etc.
- `custom/kernels`: contains custom triton kernels
- `scripts`: contains utilitary scripts for benchmarking, collecting traces, etc.

## Datasets
All prepared datasets should be stored under `data/` directory at the repository root

## Benchmarking

The tabpack model setups to be benchmarked are defined at the top of the `scripts/run_benchmark.py` file. 

Benchmarking process can be run with:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m dev.nosorozhek.scripts.run_benchmark
```

Script has several useful flags:
- `--trace` captures the traces for each case
- `--aggregate-only` skips the benchmarking part and only composes summary csv table using existing cached runs
- `--case` allows to specify which cases to run

## Profiling Datasets

From the root of the repo run the following command:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m dev.nosorozhek.scripts.run_research
```

The datasets, batch sizes and whether to use `torch.compile` or not can be configured at the top of the `scripts/run_research.py` script.

## Testing

With pytest installed, run the tests from the repository root using
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest dev/nosorozhek/tests/
```

### Optional CUDA Graph replay for Triton Muon

Set these keyword arguments on `TritonMuonAdamWPack`. Replay is off by default.

| Algorithm | Flag | Which full packs replay | Benchmark with Triton linear |
|---|---|---|---|
| `standard` (default) | `ns_cuda_graph=True` | All standard iterations | `linear-standard-graph-muon-noskip` |
| `gram` | `gram_cuda_graph=True` | Only packs selected for Gram | `linear-gram-graph-muon-noskip` |
| `gram` | `ns_cuda_graph=True` | Both Gram and standard, according to the existing FLOP heuristic | `linear-auto-graph-muon-noskip` |

Choose one flag. Compare standard replay with `linear-muon-noskip`, and the two
Gram policies with `linear-gram-muon-noskip`. For example, from the repository root:

```bash
PYTHONPATH=src:. python -m dev.nosorozhek.scripts.run_benchmark \
  --case linear-muon-noskip --case linear-standard-graph-muon-noskip \
  --output-dir .cache/standard-replay
```

Only orthogonalization is captured. Each plan retains an input, output and graph
pool. Standard iterations cast directly into a BF16 input buffer. Gram keeps
the original input precision until normalization. The first call warms up and
captures. A different plan, step count, input dtype or CUDA stream requires a
new capture. Zero iterations and nested capture use the eager implementation.
Compacted updates keep the existing fallback. Consume or clone the output of a
direct plan call before the next replay overwrites it.
