import torch
from torch import Tensor

from tabpackage import nn

from .kernels.compact_layout import CompactActivation, DropoutData, MergeData


class CompactMLPBackbonePack(nn.MLPBackbonePack):
    def forward(self, x, pack_idx=None):
        if (
            not (x.data if isinstance(x, CompactActivation) else x).is_cuda
            or pack_idx is not None
            or self.forward_impl is not self.ForwardImpl.INDEXED
            or any(type(block.activation) is not torch.nn.ReLU for block in self.blocks)
        ):
            return super().forward(
                x.dense() if isinstance(x, CompactActivation) else x, pack_idx
            )

        active_by_block = self._get_active_local_pack_idx_by_block(None)
        for block, active in zip(self.blocks, active_by_block, strict=True):
            if active is not None and active.numel() == 0:
                break
            out = block.linear(x, active, input_idx=active, compact_output=True)
            data = block.activation(out.data)
            if block.dropout.training:
                p = block.dropout.p
                if isinstance(p, Tensor):
                    p = nn._get_tensor_pack(p, active)
                if isinstance(p, Tensor) or p != 0:
                    data = DropoutData.apply(data, p, out.layout)
            if active is None:
                x = CompactActivation(data, out.layout, out.shape)
            else:
                data = MergeData.apply(
                    x.data, data, out.layout, x.layout.select(active)
                )
                x = CompactActivation(data, x.layout, x.shape)
        return x
