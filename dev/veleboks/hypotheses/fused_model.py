"""Opt-in model integration of the measured best_mix kernel."""

_STATS = {'candidate': 'best_mix', 'fused_forward_calls': 0}


def stats():
    return dict(_STATS)


def install():
    from . import h3_fused, h3_tuned

    class Selected:
        @staticmethod
        def apply(*inputs):
            _STATS['fused_forward_calls'] += 1
            return h3_tuned.first(*inputs, candidate='best_mix')

    _STATS['fused_forward_calls'] = 0
    h3_fused.FusedFirst = Selected
    h3_fused.install()


def uninstall():
    from tabpackage import nn

    from . import h3_fused

    if h3_fused._INSTALLED:
        nn.TabPack.forward = h3_fused._ORIGINAL_FORWARD
        h3_fused._INSTALLED = False
