"""Whole-output-width implicit forward plus nonmaterializing tiled backward."""

import torch
from . import h3_fused as base
from .h3_full import FusedFullFirst
from .h3_wide import WideFirst


class WideFullFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        return WideFirst.forward(ctx, *inputs)

    @staticmethod
    def backward(ctx, dy):
        return FusedFullFirst.backward(ctx, dy)


def install():
    base.FusedFirst = WideFullFirst
    base.install()
