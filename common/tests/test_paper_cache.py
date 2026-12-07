import json
from pathlib import Path

import numpy as np
import pytest

from common import data


@pytest.mark.parametrize(
    'override,broken,expected',
    [
        ({}, None, 'paper'),
        ({'widths': [1024]}, None, 'paper'),
        ({'use_paper_cache': False}, None, 'raw'),
        ({'seed': 42}, None, 'raw'),
        ({'task_type': 'binclass'}, None, 'raw'),
        ({}, 'data_root', 'raw'),
        ({}, 'dataset', 'raw'),
        ({}, 'legacy', 'raw'),
        ({}, 'missing_split', 'raw'),
        ({}, 'wrong_shape', 'raw'),
    ],
)
def test_cache_selection(tmp_path, monkeypatch, override, broken, expected):
    monkeypatch.chdir(tmp_path)
    root = Path('data')
    paper = Path('.cache/homecredit-paper')
    paper.mkdir(parents=True)
    raw = root / 'tabred/homecredit-default'
    raw.mkdir(parents=True)
    (raw / 'y.npy').touch()
    monkeypatch.setattr(data, '_raw_dir', lambda *_: 'raw')

    meta = dict(dataset='homecredit-default', seed=0, data_root='data',
                n_num=2, cat_cardinalities=[])
    if broken in ('data_root', 'dataset'):
        meta[broken] = 'other'
    if broken == 'legacy':
        del meta['seed']
    (paper / 'metadata.json').write_text(json.dumps(meta))
    for split in data.SPLITS:
        if split == 'val' and broken == 'missing_split':
            continue
        np.save(paper / f'{split}_y.npy', [1., 2.])
        width = 3 if broken == 'wrong_shape' else 2
        np.save(paper / f'{split}_x_num.npy', np.zeros((2, width)))

    result = data.load(dict(dataset='homecredit-default', cache_preprocessed=False, **override))
    if expected == 'raw':
        assert result == 'raw'
    else:
        arrays, info = result
        assert set(arrays) == set(data.SPLITS)
        assert info['n_num'] == 2
