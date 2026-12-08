"""Read an existing fused-kernel trace/cache; no GPU or remote execution."""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    output = args.bundle / 'output'
    profile = output / 'benchmark/profile'
    events = json.loads((profile / 'trace.json').read_text())['traceEvents']
    report = json.loads((profile / 'report.json').read_text())
    kernels = {}
    for name in (
        '_implicit_embedding_gemm', '_implicit_dw', '_embedding_dx_params'
    ):
        samples = [
            e for e in events if e.get('cat') == 'kernel' and e['name'] == name
        ]
        cache = next((output / 'triton-cache').rglob(name + '.json')).parent
        metadata = json.loads((cache / (name + '.json')).read_text())
        ir = (cache / (name + '.ttgir')).read_text()
        ptx = (cache / (name + '.ptx')).read_text()
        kernels[name] = {
            'gpu_ms_samples': [e['dur'] / 1000 for e in samples],
            'gpu_ms_mean': sum(e['dur'] for e in samples) / len(samples) / 1000,
            'launch': samples[0]['args'],
            'compiler_metadata': metadata,
            'ttgir_layouts': [
                line for line in ir.splitlines()
                if line.startswith(('#blocked', '#mma', '#shared'))
            ],
            'ptx_counts': {
                instruction: ptx.count(instruction)
                for instruction in (
                    'sin.approx', 'cos.approx', 'mma.sync', 'ld.local', 'st.local',
                    '0f3F22F983',
                )
            },
            'local_depot_bytes': [
                int(value) for value in re.findall(
                    r'__local_depot\d+\[(\d+)\]', ptx
                )
            ],
            'cache': str(cache),
        }
    dimensions = [
        hp['model']['numerical_embeddings']['d_embedding']
        for hp in report['sampled_hyperparameters']
    ]
    widths = [hp['model']['d_block'] for hp in report['sampled_hyperparameters']]
    pack, batch, features, embedding_max, input_columns = 16, 256, 612, 32, 20061
    counts = {
        'sampled_dimensions': dimensions,
        'sampled_widths': widths,
        'useful_unique_cos': batch * features * sum(d - 1 for d in dimensions),
        'wide_forward_logical_cos_slots': pack * batch * 20064,
        'narrow_forward_logical_cos_slots': pack * batch * 20096 * 4,
        'dw_logical_cos_slots': pack * batch * 20096 * 4,
        'dx_cos_slots': pack * batch * features * embedding_max,
        'dx_sin_slots': pack * batch * features * embedding_max,
        'dx_ctas': pack * features * (batch // 32),
        'dx_logical_dy_load_bytes': (
            pack * features * (batch // 32) * 32 * 512 * 2
        ),
        'dx_logical_weight_load_bytes': (
            pack * features * (batch // 32) * 512 * embedding_max * 4
        ),
        'dw_active_n128_tiles': sum((width + 127) // 128 for width in widths),
        'dw_padded_n128_tiles': pack * 4,
    }
    audit = {
        'run_id': args.bundle.name,
        'source': str(profile / 'trace.json'),
        'environment': report['environment'],
        'shape': {
            'P': pack, 'B': batch, 'F': features, 'Emax': embedding_max,
            'K': input_columns, 'Nmax': 512,
        },
        'kernels': kernels,
        'logical_counts_not_hardware_counters': counts,
        'interpretation': {
            'forward_lane_mapping': (
                'Actual blocked layout [threadsPerWarp 1,32] spans embedding '
                'channels. Emax32 means lanes share one feature X value per row. '
                'A same-address warp load is broadcast/coalesced, not 32 unrelated '
                'DRAM transactions; TTGIR nevertheless stages replicated X values.'
            ),
            'weight_coalescing': (
                'Forward W loader has threadsPerWarp[32,1]: adjacent lanes follow '
                'contiguous K within a weight row. dX W similarly follows E32. '
                'K20061 causes row-start misalignment, not a fully strided warp.'
            ),
            'occupancy': (
                'Forward trace occupancy0% is an invalid static-SMEM estimate: '
                'kernel executed. regs255 and shared86528 support one resident '
                '256-thread CTA per SM; grid64 CTAs limits waves on48SM.'
            ),
            'trig_reduction': (
                'No sin.approx/cos.approx PTX: libdevice range reduction and '
                'polynomial implementation. dX has8 scalar argument-reduction '
                'multiply sites, not16: normal sin/cos reduction already shares '
                'common subexpressions. Separate trig warps can add exchange '
                'and lose this sharing.'
            ),
            'local_memory': (
                'The 28-byte local depot and local loads/stores are visible in '
                'libdevice huge-argument reduction slow paths. This alone does '
                'not establish register spilling or runtime local-memory traffic.'
            ),
            'counts': (
                'Logical source-level slots and loads; L1/L2/broadcast/compiler '
                'elimination may reduce actual transactions. No Nsight counters '
                'were probed.'
            ),
        },
        'candidates': [
            'Tune moderate N/M tiles to reduce255regs and86KBshared; e.g '
            'BM32 BN256 BK32 stages1, then compare occupancy and latency.',
            'Split numerical prefix19584 from477 categorical columns; avoid '
            'trig on category-only tiles, and load distinct X features before '
            'broadcast across channels.',
            'Group models by actual embedding dimension with virtual active K '
            'mapping to padded W; skip masked embedding channels inside fused '
            'dot without changing parameter storage or Muon normalization.',
            'Batch2/4 adjacent features per dX CTA (BE64/128) and testBM32/64; '
            'reuse DY and reduce CTA granularity. Preserve per-feature reduction.',
            'Evaluate FP32 phase followed by guarded split-constant range '
            'reduction and SFU sin/cos; fallback to libdevice for large/nonfinite '
            'phase. Validate errors on actual phase distribution and stress.',
        ],
        'sources': [
            'https://docs.nvidia.com/cuda/archive/13.4.2/cuda-c-best-practices-guide/index.html',
            'https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html',
            'https://docs.nvidia.com/cuda/archive/13.3.1/libdevice-users-guide/__nv_sincosf.html',
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'out': str(args.out), 'counts': counts}, indent=2))


if __name__ == '__main__':
    main()
