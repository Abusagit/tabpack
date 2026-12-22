"""Compatibility imports for the development scripts."""

from tabpackage._kernels.active.grouped_fixed_optimizer import (
    _prepare as _prepare,
    _finish_norm as _finish_norm,
    _mm as _mm,
    _apply as _apply,
    _adam_bias as _adam_bias,
    _validate_gradients as _validate_gradients,
    GroupedFixedMuonAdamW as GroupedFixedMuonAdamW,
)
