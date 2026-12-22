"""Verify that widening Maps changes only the intended candidate slots."""

import copy

from common.run import sample_hyperparameters
from dev.fvelikon.maps_wide import WIDTHS, configs
from tabpackage._kernels.config import KernelConfig


def test_paired_width_draws():
    reference = None
    changed = None
    for width in sorted(WIDTHS):
        variants = dict(configs(width))
        assert set(variants) == {'native', 'skip', 'active'}
        for name, cfg in variants.items():
            assert cfg['compile_model'] and cfg['widths'][-1] == width
            assert cfg['compile_optimizer_muon_newton_schulz'] == (name != 'active')
            assert cfg.get('muon_skip_zero_updates', False) == (name == 'skip')
            plan = KernelConfig.parse(cfg['kernels'])
            assert (plan.layout == 'active_grouped_first') == (name == 'active')
            assert cfg['n_models'] == 64 and cfg['batch_size'] == 1024
            draws = sample_hyperparameters(cfg)
            if reference is None:
                reference = copy.deepcopy(draws)
            if width > 1024:
                wide = {
                    i for i, h in enumerate(draws) if h['model']['d_block'] == width
                }
                if changed is None:
                    changed = wide
                assert len(wide) == 9 and wide == changed
                for i in wide:
                    draws[i]['model']['d_block'] = 1024
            assert draws == reference
