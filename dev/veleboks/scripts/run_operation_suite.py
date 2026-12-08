"""Select one tuned operation, then use the unchanged shared ABBA suite."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('first', 'embeddings'), required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--out', default='../output/benchmark')
    a = p.parse_args()
    if a.kind == 'first':
        os.environ['TABPACK_H3_TUNED_CASE'] = a.candidate
        module = 'dev.veleboks.hypotheses.h3_tuned'
        case = 'h3_tuned'
    else:
        os.environ['TABPACK_EMBEDDING_VARIANT'] = a.candidate
        module = 'dev.veleboks.hypotheses.embedding_warp'
        case = 'embedding_warp_tuned'
    print('Selected operation:', a.kind, a.candidate, flush=True)
    from dev.veleboks.scripts.hypothesis_suite import main as suite
    sys.argv = ['hypothesis_suite.py', '--case', case, '--module', module, '--out', a.out]
    suite()


if __name__ == '__main__':
    main()
