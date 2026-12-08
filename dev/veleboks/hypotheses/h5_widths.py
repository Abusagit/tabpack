"""H5: apply the team's existing grouped rectangular kernel to first Linear only.

Kernel sources are copied byte-for-byte from origin/nosorozhek/profiling at
f467ea9. Parameters, first-layer input columns, Muon, and other layers are intact.
"""

from dev.nosorozhek.custom.triton_linear_pack import TritonGroupedLinearPack
from tabpackage import nn


def convert_first_linear(model):
    first = model.backbone.blocks[0].linear
    # Preserve parameter identities, RNG trajectory, shapes, and optimizer wiring.
    # This subclass adds only launch-layout caches to the native LinearPack.
    first.__class__ = TritonGroupedLinearPack
    first._prefix_layout_key = None
    first._prefix_buffers = ()
    first._prefix_cache = {}
    return first


def install():
    original = nn.TabPack.__init__

    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        convert_first_linear(self)

    nn.TabPack.__init__ = initialize
