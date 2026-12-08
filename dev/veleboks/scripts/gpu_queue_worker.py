"""Server-side GPU lease, hardware guard and idle check; no torch before lock."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--torch-version', default='2.14.0+cu126')
    p.add_argument('--idle-timeout', type=int, default=900)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    lockroot = Path.home() / '.cache/tabpack-gpu-locks'
    lockroot.mkdir(parents=True, exist_ok=True)
    with (lockroot / (a.gpu_uuid + '.lock')).open('a+') as lease:
        print('[lease] waiting for', a.gpu_uuid, flush=True)
        fcntl.flock(lease, fcntl.LOCK_EX)
        print('[lease] acquired', a.gpu_uuid, flush=True)
        os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu_uuid
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['PYTHONPATH'] = (
            str(Path.cwd()) + os.pathsep + os.environ.get('PYTHONPATH', '')
        )
        for key, path in [
            ('TORCHINDUCTOR_CACHE_DIR', '../output/inductor-cache'),
            ('TRITON_CACHE_DIR', '../output/triton-cache'),
        ]:
            os.environ[key] = str(Path(path).resolve())
        deadline = time.monotonic() + a.idle_timeout
        stable = 0
        while stable < 3:
            raw = subprocess.check_output(
                [
                    'nvidia-smi',
                    '-i',
                    a.gpu_uuid,
                    '--query-gpu=uuid,name,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits',
                ],
                text=True,
            ).strip()
            uuid, name, memory, util = [x.strip() for x in raw.split(',')]
            if uuid != a.gpu_uuid or name != 'NVIDIA RTX A4000':
                raise RuntimeError('Hardware mismatch: ' + raw)
            stable = stable + 1 if int(memory) < 1200 and int(util) < 5 else 0
            if time.monotonic() > deadline:
                raise RuntimeError(
                    'No idle window; no other processes were touched: ' + raw
                )
            if stable < 3:
                print('[lease] idle check:', raw, flush=True)
                time.sleep(3)
        import torch

        if torch.__version__ != a.torch_version:
            raise RuntimeError('Environment mismatch: ' + torch.__version__)
        print('[lease] environment verified', torch.__version__, flush=True)
        Path('../output/lease.json').write_text(
            json.dumps(
                {
                    'gpu_uuid': a.gpu_uuid,
                    'torch': torch.__version__,
                    'pid': os.getpid(),
                    'command': command,
                },
                indent=2,
            )
        )
        # This process has not created a CUDA context. Hold lease across the child.
        os.environ['TABPACK_GPU_LEASE_FD'] = str(lease.fileno())
        return subprocess.call([sys.executable, *command], pass_fds=(lease.fileno(),))


if __name__ == '__main__':
    raise SystemExit(main())
