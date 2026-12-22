"""Compatibility imports for the development scripts."""

from tabpackage._kernels.active.fixed_slot_matrix import (
    _bias_gradient as _bias_gradient,
    matrix_shapes as matrix_shapes,
    active_members as active_members,
    FixedSlotGemm as FixedSlotGemm,
    RectangularFixedSlotPlan as RectangularFixedSlotPlan,
    _feature_columns as _feature_columns,
    FeatureColumnTransfer as FeatureColumnTransfer,
    _GatherFeatureColumns as _GatherFeatureColumns,
)
