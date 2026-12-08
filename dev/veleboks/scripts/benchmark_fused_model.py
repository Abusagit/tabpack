"""Repeat the shared model ABBA benches with explicit common.run variant."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    output = Path('../output').resolve()
    subprocess.run(
        [sys.executable, 'dev/veleboks/scripts/check_fused_model.py'],
        cwd=ROOT,
        check=True,
        pass_fds=(int(os.environ['TABPACK_GPU_LEASE_FD']),),
    )
    for dataset in ('homecredit-default', 'maps-routing', 'california'):
        config = json.loads(
            (
                ROOT / f'dev/veleboks/configs/{dataset}-diverse-embeddings.json'
            ).read_text()
        )
        config['data_root'] = '/home/skobeleviv/tabpack-data/tabred-v0.1.2'
        config['use_cublas_muon'] = True
        path = output / f'{dataset}-grouped.json'
        path.write_text(json.dumps(config, indent=2) + '\n')

        subprocess.run(
            [
                sys.executable,
                'dev/veleboks/scripts/hypothesis_suite.py',
                '--case',
                'fused_model',
                '--module',
                '',
                '--steps',
                '20' if dataset == 'california' else '40',
                '--variant',
                'fused-embeddings',
                '--config',
                str(path),
                '--out',
                str(output / dataset),
            ],
            cwd=ROOT,
            check=True,
            pass_fds=(int(os.environ['TABPACK_GPU_LEASE_FD']),),
        )


if __name__ == '__main__':
    main()
