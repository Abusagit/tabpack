#!/usr/bin/env bash
# One compiled Maps phase on a single authorized, idle GPU.
# Run from the repository root with PYTHONPATH=src:. and CUDA_VISIBLE_DEVICES=GPU-...
set -euo pipefail

workload=${1:?expected workload}
variant=${2:?expected case}
phase=${3:?expected phase}
case "$phase" in forward|backward|optimizer) ;; *) echo "Invalid phase" >&2; exit 2 ;; esac
uuid=${CUDA_VISIBLE_DEVICES:?expected GPU UUID}
image=${IMAGE:-tabpack:cu132}

# Keep the idle check on the host. Docker reports PIDs in a separate namespace.
check_gpu() {
    python -c 'import os,sys
from common.sweep import check_gpu
check_gpu(os.environ["CUDA_VISIBLE_DEVICES"], initial=sys.argv[1]=="initial")' "$1"
}

mkdir -p .cache
out=$(mktemp -d .cache/maps-ncu.XXXXXXXX)
echo "Output $out"
python - "$workload" "$variant" "$out" <<'PY'
import json
import sys
from pathlib import Path

from dev.fvelikon.maps_comparison import WIDE, WORKLOADS, configs

workload, key, out = sys.argv[1:]
if workload not in WORKLOADS + WIDE:
    raise SystemExit('Unknown Maps workload')
cfg = dict(configs(workload))[key]
if not cfg['compile_model']:
    raise SystemExit('Expected torch.compile')
Path(out, 'input.json').write_text(json.dumps(cfg, indent=2))
PY

# Match the host GPU reservation owner inside the container. Keep code
# and data read-only, with only this run's output mounted writable.
data=$(cd data && pwd -P)
check_gpu initial
docker run --rm --network none --gpus "device=$uuid" --cap-add=SYS_ADMIN \
    --user "$(id -u):$(id -g)" -e USER="$(id -un)" --shm-size=1g \
    -e OMP_NUM_THREADS=2 -e TORCHINDUCTOR_COMPILE_THREADS=4 \
    -v "$PWD/src:/workspace/src:ro" -v "$PWD/common:/workspace/common:ro" \
    -v "$data:/workspace/data:ro" -v "$PWD/$out:/workspace/.cache" \
    "$image" ncu --profile-from-start off --section LaunchStats \
    --section Occupancy --section SpeedOfLight --section SchedulerStats \
    --section MemoryWorkloadAnalysis --section WarpStateStats \
    --export ".cache/$phase" python -m common.run .cache/input.json \
    --profile nvtx --capture-phase "$phase" --epoch 1 --wait 7 --warmup 3 \
    --steps 1 --num-steps 11 --out .cache/report
check_gpu final
test -s "$out/$phase.ncu-rep"
printf '%s\n' "$uuid" > "$out/gpu.txt"
