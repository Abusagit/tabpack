"""Install ONE experimental variant and call unmodified common.run."""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True)
    p.add_argument('--module')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    os.environ['TABPACK_HYPOTHESIS'] = a.case
    if a.case != 'baseline' and a.module:
        importlib.import_module(a.module).install()
    import torch

    from common import run

    instances = []
    original = run._BoundedInstrumenter

    class WallWindow(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.wall_start = self.wall_end = None
            self.active_peak_mib = None
            instances.append(self)

        def phase(self, name):
            if (
                name == 'gather'
                and self.wall_start is None
                and self.step
                == self.start_step + self.schedule.wait + self.schedule.warmup
            ):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self.wall_start = time.perf_counter()
            return super().phase(name)

        def _end(self):
            super()._end()
            torch.cuda.synchronize()
            self.wall_end = time.perf_counter()
            self.active_peak_mib = torch.cuda.max_memory_allocated() / 2**20

    run._BoundedInstrumenter = WallWindow
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    report = run.main(command)
    inst = instances[-1]
    assert inst.wall_start and inst.wall_end
    report['active_wall_ms_per_step'] = (
        (inst.wall_end - inst.wall_start) * 1000 / inst.schedule.active
    )
    report['active_peak_allocated_mib'] = inst.active_peak_mib
    report['hypothesis'] = a.case
    if report['variant'] == 'fused-embeddings':
        from dev.veleboks.hypotheses.fused_model import stats

        report['kernel_dispatch'] = stats()
        assert report['kernel_dispatch']['fused_forward_calls'] > 0
    out = Path(command[command.index('--out') + 1])
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
