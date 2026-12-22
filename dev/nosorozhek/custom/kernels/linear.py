"""Compatibility imports for the development scripts."""

from tabpackage._kernels.padded.kernels.linear import (
    _packed_matmul as _packed_matmul,
    _TritonLinearFunction as _TritonLinearFunction,
    grouped_linear as grouped_linear,
)
