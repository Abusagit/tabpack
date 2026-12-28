"""Cosine embeddings with a compact numerical and categorical prefix."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .utils import resolve_cosine_dtypes

TWO_PI = tl.constexpr(2 * math.pi)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': size}, num_warps=warps)
        for size, warps in ((128, 4), (256, 4), (512, 4), (1024, 8))
    ],
    key=[
        'BATCH_SIZE', 'NUM_FEATURES', 'MAX_EMBEDDING_SIZE', 'CATEGORICAL_WIDTH',
        'INPUT_MODEL_STRIDE', 'INPUT_BATCH_STRIDE', 'INPUT_FEATURE_STRIDE',
        'CATEGORICAL_MODEL_STRIDE', 'CATEGORICAL_BATCH_STRIDE',
        'CATEGORICAL_CHANNEL_STRIDE',
    ],
)
@triton.jit
def _forward(
    input_ptr,
    frequency_ptr,
    phase_ptr,
    affine_scale_ptr,
    affine_shift_ptr,
    embedding_sizes_ptr,
    categorical_ptr,
    output_ptr,
    BATCH_SIZE: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    MAX_EMBEDDING_SIZE: tl.constexpr,
    CATEGORICAL_WIDTH: tl.constexpr,
    INPUT_MODEL_STRIDE: tl.constexpr,
    INPUT_BATCH_STRIDE: tl.constexpr,
    INPUT_FEATURE_STRIDE: tl.constexpr,
    CATEGORICAL_MODEL_STRIDE: tl.constexpr,
    CATEGORICAL_BATCH_STRIDE: tl.constexpr,
    CATEGORICAL_CHANNEL_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    model_idx = tl.program_id(1)
    output_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    output_width = NUM_FEATURES * MAX_EMBEDDING_SIZE + CATEGORICAL_WIDTH
    batch_indices, output_channels = (
        output_offsets // output_width,
        output_offsets % output_width,
    )
    embedding_size = tl.load(embedding_sizes_ptr + model_idx)
    feature_indices, embedding_channels = (
        output_channels // embedding_size,
        output_channels % embedding_size,
    )
    numerical_mask = (batch_indices < BATCH_SIZE) & (
        output_channels < NUM_FEATURES * embedding_size
    )
    feature_values = tl.load(
        input_ptr
        + model_idx * INPUT_MODEL_STRIDE
        + batch_indices * INPUT_BATCH_STRIDE
        + feature_indices * INPUT_FEATURE_STRIDE,
        numerical_mask,
        0,
    ).to(tl.float32)
    frequency_offsets = (model_idx * NUM_FEATURES + feature_indices) * (
        MAX_EMBEDDING_SIZE - 1
    ) + tl.maximum(embedding_channels - 1, 0)
    frequencies = tl.load(
        frequency_ptr + frequency_offsets, numerical_mask & (embedding_channels > 0), 0
    ).to(tl.float32)
    phases = tl.load(
        phase_ptr + frequency_offsets, numerical_mask & (embedding_channels > 0), 0
    ).to(tl.float32)
    angles = feature_values * (frequencies * TWO_PI) + phases * TWO_PI
    embedding_values = tl.where(embedding_channels == 0, feature_values, tl.cos(angles))
    affine_offsets = (
        model_idx * NUM_FEATURES + feature_indices
    ) * MAX_EMBEDDING_SIZE + embedding_channels
    affine_scales = tl.load(affine_scale_ptr + affine_offsets, numerical_mask, 0).to(
        tl.float32
    )
    affine_shifts = tl.load(affine_shift_ptr + affine_offsets, numerical_mask, 0).to(
        tl.float32
    )
    output_values = tl.where(
        numerical_mask, affine_shifts + affine_scales * embedding_values, 0
    )
    if CATEGORICAL_WIDTH:
        categorical_channels = output_channels - NUM_FEATURES * embedding_size
        categorical_values = tl.load(
            categorical_ptr
            + model_idx * CATEGORICAL_MODEL_STRIDE
            + batch_indices * CATEGORICAL_BATCH_STRIDE
            + categorical_channels * CATEGORICAL_CHANNEL_STRIDE,
            (batch_indices < BATCH_SIZE)
            & (categorical_channels >= 0)
            & (categorical_channels < CATEGORICAL_WIDTH),
            0,
        )
        output_values = tl.where(
            (categorical_channels >= 0) & (categorical_channels < CATEGORICAL_WIDTH),
            categorical_values,
            output_values,
        )
    tl.store(
        output_ptr + model_idx * BATCH_SIZE * output_width + output_offsets,
        output_values,
        batch_indices < BATCH_SIZE,
    )


@triton.autotune(
    configs=[triton.Config({}, num_warps=warps) for warps in (2, 4, 8)],
    key=[
        'BATCH_SIZE', 'NUM_FEATURES', 'MAX_EMBEDDING_SIZE', 'CATEGORICAL_WIDTH',
        'INPUT_MODEL_STRIDE', 'INPUT_BATCH_STRIDE', 'INPUT_FEATURE_STRIDE',
        'GRAD_MODEL_STRIDE', 'GRAD_BATCH_STRIDE', 'GRAD_CHANNEL_STRIDE',
        'BATCH_TILE_SIZE', 'EMBEDDING_BLOCK_SIZE', 'NEED_INPUT_GRAD',
    ],
)
@triton.jit
def _backward(
    input_ptr,
    frequency_ptr,
    phase_ptr,
    affine_scale_ptr,
    embedding_sizes_ptr,
    output_grad_ptr,
    input_grad_ptr,
    partial_grads_ptr,
    BATCH_SIZE: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    MAX_EMBEDDING_SIZE: tl.constexpr,
    CATEGORICAL_WIDTH: tl.constexpr,
    INPUT_MODEL_STRIDE: tl.constexpr,
    INPUT_BATCH_STRIDE: tl.constexpr,
    INPUT_FEATURE_STRIDE: tl.constexpr,
    GRAD_MODEL_STRIDE: tl.constexpr,
    GRAD_BATCH_STRIDE: tl.constexpr,
    GRAD_CHANNEL_STRIDE: tl.constexpr,
    NUM_BATCH_TILES: tl.constexpr,
    BATCH_TILE_SIZE: tl.constexpr,
    EMBEDDING_BLOCK_SIZE: tl.constexpr,
    NEED_INPUT_GRAD: tl.constexpr,
):
    model_feature_idx, batch_tile_idx = (tl.program_id(0), tl.program_id(1))
    model_idx, feature_idx = (
        model_feature_idx // NUM_FEATURES,
        model_feature_idx % NUM_FEATURES,
    )
    batch_indices = batch_tile_idx * BATCH_TILE_SIZE + tl.arange(0, BATCH_TILE_SIZE)
    embedding_channels = tl.arange(0, EMBEDDING_BLOCK_SIZE)
    embedding_size = tl.load(embedding_sizes_ptr + model_idx)
    feature_values = tl.load(
        input_ptr
        + model_idx * INPUT_MODEL_STRIDE
        + batch_indices * INPUT_BATCH_STRIDE
        + feature_idx * INPUT_FEATURE_STRIDE,
        batch_indices < BATCH_SIZE,
        0,
    ).to(tl.float32)
    frequency_offsets = model_feature_idx * (MAX_EMBEDDING_SIZE - 1) + tl.maximum(
        embedding_channels - 1, 0
    )
    frequencies = tl.load(
        frequency_ptr + frequency_offsets,
        (embedding_channels > 0) & (embedding_channels < embedding_size),
        0,
    ).to(tl.float32)
    phases = tl.load(
        phase_ptr + frequency_offsets,
        (embedding_channels > 0) & (embedding_channels < embedding_size),
        0,
    ).to(tl.float32)
    affine_scales = tl.load(
        affine_scale_ptr + model_feature_idx * MAX_EMBEDDING_SIZE + embedding_channels,
        embedding_channels < embedding_size,
        0,
    ).to(tl.float32)
    angles = (
        feature_values[:, None] * (frequencies[None, :] * TWO_PI)
        + phases[None, :] * TWO_PI
    )
    embedding_values = tl.where(
        embedding_channels[None, :] == 0, feature_values[:, None], tl.cos(angles)
    )
    output_grads = tl.load(
        output_grad_ptr
        + model_idx * GRAD_MODEL_STRIDE
        + batch_indices[:, None] * GRAD_BATCH_STRIDE
        + (feature_idx * embedding_size + embedding_channels[None, :])
        * GRAD_CHANNEL_STRIDE,
        (batch_indices[:, None] < BATCH_SIZE)
        & (embedding_channels[None, :] < embedding_size),
        0,
    ).to(tl.float32)
    embedding_grads = output_grads * affine_scales[None, :]
    scaled_phase_grads = embedding_grads * -tl.sin(angles) * TWO_PI
    scaled_phase_grads = tl.where(
        embedding_channels[None, :] > 0, scaled_phase_grads, 0
    )
    if NEED_INPUT_GRAD:
        raw_input_grads = tl.sum(
            tl.where(embedding_channels[None, :] == 0, embedding_grads, 0), 1
        ).to(input_ptr.dtype.element_ty)
        cosine_input_grads = tl.sum(scaled_phase_grads * frequencies[None, :], 1).to(
            input_ptr.dtype.element_ty
        )
        input_grads = raw_input_grads + cosine_input_grads
        tl.store(
            input_grad_ptr
            + (model_idx * BATCH_SIZE + batch_indices) * NUM_FEATURES
            + feature_idx,
            input_grads,
            batch_indices < BATCH_SIZE,
        )
    partial_group_stride = tl.num_programs(0) * NUM_BATCH_TILES * MAX_EMBEDDING_SIZE
    partial_offsets = (
        partial_grads_ptr
        + (model_feature_idx * NUM_BATCH_TILES + batch_tile_idx) * MAX_EMBEDDING_SIZE
        + embedding_channels
    )
    active_channels = embedding_channels < embedding_size
    tl.store(
        partial_offsets,
        tl.sum(scaled_phase_grads * feature_values[:, None], 0),
        active_channels,
    )
    tl.store(
        partial_offsets + partial_group_stride,
        tl.sum(scaled_phase_grads, 0),
        active_channels,
    )
    tl.store(
        partial_offsets + 2 * partial_group_stride,
        tl.sum(output_grads * embedding_values, 0),
        active_channels,
    )
    tl.store(
        partial_offsets + 3 * partial_group_stride,
        tl.sum(output_grads, 0),
        active_channels,
    )


@triton.autotune(
    configs=[triton.Config({}, num_warps=warps) for warps in (2, 4, 8)],
    key=['MAX_EMBEDDING_SIZE', 'NUM_BATCH_TILES', 'NUM_FEATURES', 'NUM_MODEL_FEATURES'],
)
@triton.jit
def _reduce(
    partial_grads_ptr,
    embedding_sizes_ptr,
    frequency_grad_ptr,
    phase_grad_ptr,
    affine_scale_grad_ptr,
    affine_shift_grad_ptr,
    MAX_EMBEDDING_SIZE: tl.constexpr,
    NUM_BATCH_TILES: tl.constexpr,
    NUM_FEATURES: tl.constexpr,
    NUM_MODEL_FEATURES: tl.constexpr,
    BATCH_TILE_BLOCK_SIZE: tl.constexpr,
    EMBEDDING_BLOCK_SIZE: tl.constexpr,
):
    model_feature_idx = tl.program_id(0)
    embedding_size = tl.load(embedding_sizes_ptr + model_feature_idx // NUM_FEATURES)
    batch_tile_indices, embedding_channels = (
        tl.arange(0, BATCH_TILE_BLOCK_SIZE),
        tl.arange(0, EMBEDDING_BLOCK_SIZE),
    )
    partial_offsets = (
        model_feature_idx * NUM_BATCH_TILES + batch_tile_indices[:, None]
    ) * MAX_EMBEDDING_SIZE + embedding_channels[None, :]
    partial_mask = (batch_tile_indices[:, None] < NUM_BATCH_TILES) & (
        embedding_channels[None, :] < embedding_size
    )
    partial_group_stride = NUM_MODEL_FEATURES * NUM_BATCH_TILES * MAX_EMBEDDING_SIZE
    frequency_grads = tl.sum(
        tl.load(partial_grads_ptr + partial_offsets, partial_mask, 0), 0
    )
    phase_grads = tl.sum(
        tl.load(
            partial_grads_ptr + partial_group_stride + partial_offsets, partial_mask, 0
        ),
        0,
    )
    affine_scale_grads = tl.sum(
        tl.load(
            partial_grads_ptr + 2 * partial_group_stride + partial_offsets,
            partial_mask,
            0,
        ),
        0,
    )
    affine_shift_grads = tl.sum(
        tl.load(
            partial_grads_ptr + 3 * partial_group_stride + partial_offsets,
            partial_mask,
            0,
        ),
        0,
    )
    tl.store(
        frequency_grad_ptr
        + model_feature_idx * (MAX_EMBEDDING_SIZE - 1)
        + embedding_channels
        - 1,
        frequency_grads,
        (embedding_channels > 0) & (embedding_channels < MAX_EMBEDDING_SIZE),
    )
    tl.store(
        phase_grad_ptr
        + model_feature_idx * (MAX_EMBEDDING_SIZE - 1)
        + embedding_channels
        - 1,
        phase_grads,
        (embedding_channels > 0) & (embedding_channels < MAX_EMBEDDING_SIZE),
    )
    tl.store(
        affine_scale_grad_ptr
        + model_feature_idx * MAX_EMBEDDING_SIZE
        + embedding_channels,
        affine_scale_grads,
        embedding_channels < MAX_EMBEDDING_SIZE,
    )
    tl.store(
        affine_shift_grad_ptr
        + model_feature_idx * MAX_EMBEDDING_SIZE
        + embedding_channels,
        affine_shift_grads,
        embedding_channels < MAX_EMBEDDING_SIZE,
    )


class _CompactCosine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inputs,
        frequencies,
        phases,
        affine_scales,
        affine_shifts,
        embedding_sizes,
        categorical_inputs,
    ):
        pack_size, batch_size, num_features = inputs.shape
        max_embedding_size, categorical_width = (
            affine_scales.shape[-1],
            categorical_inputs.shape[-1],
        )
        output_dtype = resolve_cosine_dtypes(
            inputs,
            frequencies,
            phases,
            affine_scales,
            affine_shifts,
            categorical_inputs,
        )
        output = torch.empty(
            (
                pack_size,
                batch_size,
                num_features * max_embedding_size + categorical_width,
            ),
            device=inputs.device,
            dtype=output_dtype,
        )
        if batch_size and num_features:
            def grid(meta):
                return (
                    triton.cdiv(
                        batch_size * (num_features * max_embedding_size
                                      + categorical_width),
                        meta['BLOCK_SIZE'],
                    ),
                    pack_size,
                )

            _forward[grid](
                inputs,
                frequencies,
                phases,
                affine_scales,
                affine_shifts,
                embedding_sizes,
                categorical_inputs,
                output,
                batch_size,
                num_features,
                max_embedding_size,
                categorical_width,
                *inputs.stride(),
                *categorical_inputs.stride(),
                enable_fp_fusion=False,
            )
        elif not num_features:
            output.copy_(categorical_inputs)
        ctx.save_for_backward(
            inputs, frequencies, phases, affine_scales, embedding_sizes
        )
        ctx.categorical_width = categorical_width
        return output

    @staticmethod
    def backward(ctx, grad_output):
        inputs, frequencies, phases, affine_scales, embedding_sizes = ctx.saved_tensors
        pack_size, batch_size, num_features = inputs.shape
        max_embedding_size, categorical_width = (
            affine_scales.shape[-1],
            ctx.categorical_width,
        )
        needs_input_grad = ctx.needs_input_grad[0]
        if not batch_size or not num_features:
            categorical_grads = (
                grad_output[..., :categorical_width]
                if ctx.needs_input_grad[6]
                else None
            )
            return (
                torch.zeros_like(inputs) if needs_input_grad else None,
                torch.zeros_like(frequencies),
                torch.zeros_like(phases),
                torch.zeros_like(affine_scales),
                torch.zeros_like(affine_scales),
                None,
                categorical_grads,
            )
        input_grads = (
            torch.empty(inputs.shape, device=inputs.device, dtype=inputs.dtype)
            if needs_input_grad
            else None
        )
        frequency_grads, phase_grads, affine_scale_grads, affine_shift_grads = (
            torch.empty_like(parameter)
            for parameter in (frequencies, phases, affine_scales, affine_scales)
        )
        batch_tile_size = 32
        num_batch_tiles = triton.cdiv(batch_size, batch_tile_size)
        partial_grads = torch.empty(
            (4, pack_size * num_features, num_batch_tiles, max_embedding_size),
            device=inputs.device,
            dtype=torch.float32,
        )
        _backward[pack_size * num_features, num_batch_tiles](
            inputs,
            frequencies,
            phases,
            affine_scales,
            embedding_sizes,
            grad_output,
            input_grads,
            partial_grads,
            batch_size,
            num_features,
            max_embedding_size,
            categorical_width,
            *inputs.stride(),
            *grad_output.stride(),
            num_batch_tiles,
            batch_tile_size,
            triton.next_power_of_2(max_embedding_size),
            NEED_INPUT_GRAD=needs_input_grad,
            enable_fp_fusion=False,
        )
        _reduce[pack_size * num_features,](
            partial_grads,
            embedding_sizes,
            frequency_grads,
            phase_grads,
            affine_scale_grads,
            affine_shift_grads,
            max_embedding_size,
            num_batch_tiles,
            num_features,
            pack_size * num_features,
            triton.next_power_of_2(num_batch_tiles),
            triton.next_power_of_2(max_embedding_size),
        )
        # One-hot inputs do not require gradients. Keep this differentiable for callers
        # passing a learned categorical representation as well.
        categorical_grads = None
        if categorical_width and ctx.needs_input_grad[6]:
            categorical_columns = num_features * embedding_sizes[
                :, None, None
            ] + torch.arange(categorical_width, device=inputs.device)
            categorical_grads = grad_output.gather(
                -1, categorical_columns.expand(-1, batch_size, -1)
            )
        return (
            input_grads,
            frequency_grads,
            phase_grads,
            affine_scale_grads,
            affine_shift_grads,
            None,
            categorical_grads,
        )


def compact_cosine(
    inputs,
    frequencies,
    phases,
    affine_scales,
    affine_shifts,
    embedding_sizes,
    categorical_inputs,
):
    return _CompactCosine.apply(
        inputs,
        frequencies,
        phases,
        affine_scales,
        affine_shifts,
        embedding_sizes,
        categorical_inputs,
    )
