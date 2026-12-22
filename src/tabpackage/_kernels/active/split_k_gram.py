"""Partition the K reduction for rectangular Muon Gram products."""

import torch
import triton
import triton.language as tl

from tabpackage._kernels.active.fixed_slot_matrix import FixedSlotGemm, active_members

_REDUCTION_BLOCK = 1024


@triton.jit
def _reduce_gram_partials(
    Partials, Out, Descriptors, Tasks, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    task = Tasks + tl.program_id(0) * 2
    desc = Descriptors + tl.load(task) * 4
    start = tl.load(desc)
    out = tl.load(desc + 1)
    size = tl.load(desc + 2)
    num_parts = tl.load(desc + 3)
    j = tl.load(task + 1) + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for part in tl.static_range(SPLITS):
        acc += tl.load(
            Partials + start + part * size + j, (j < size) & (part < num_parts), 0
        )
    tl.store(Out + out + j, acc, j < size)


class SplitKGram:
    """Compute Gram blocks with FP32 partials packed by active candidate.

    Scratch contains consecutive ``[part, row, column]`` blocks per candidate.
    Reduction writes only active slots in the original Gram output buffer.
    """

    def __init__(self, descriptors, active, *, device, tile, split_k):
        if split_k not in (2, 4):
            raise ValueError('Expected 2 or 4 K partitions')
        self.active = active_members(active, len(descriptors))
        self.device, self.split_k = device, split_k
        partials, reduction, tasks = [], [], []
        scratch_size = 0
        bk = tile[2]
        for model in self.active:
            ao, bo, co, m, n, k, am, ak, bk_stride, bn, cm, _, _ = descriptors[model]
            if cm != n:
                raise ValueError('Split-K Gram requires contiguous output matrices')
            # Split on reduction tile boundaries without creating empty parts.
            tiles = triton.cdiv(k, bk)
            parts = min(split_k, tiles)
            size = m * n
            for part in range(parts):
                begin = (part * tiles // parts) * bk
                end = min(k, ((part + 1) * tiles // parts) * bk)
                partials.append(
                    (
                        ao + begin * ak,
                        bo + begin * bk_stride,
                        scratch_size + part * size,
                        m,
                        n,
                        end - begin,
                        am,
                        ak,
                        bk_stride,
                        bn,
                        n,
                        0,
                        0,
                    )
                )
            tasks.extend((len(reduction), j) for j in range(0, size, _REDUCTION_BLOCK))
            reduction.append((scratch_size, co, size, parts))
            scratch_size += parts * size
        self.partials = FixedSlotGemm(partials, None, device=device, tile=tile)
        self.reduction = torch.tensor(reduction, dtype=torch.int64, device=device)
        self.tasks = torch.tensor(tasks, dtype=torch.int64, device=device).reshape(
            -1, 2
        )
        self.workspace_size = scratch_size

    def empty_workspace(self):
        return torch.empty(self.workspace_size, device=self.device, dtype=torch.float32)

    def run(self, a, b, out, *, workspace):
        if len(self.tasks):
            self.partials.run(a, b, workspace)
            _reduce_gram_partials[(len(self.tasks),)](
                workspace,
                out,
                self.reduction,
                self.tasks,
                self.split_k,
                _REDUCTION_BLOCK,
                num_warps=4,
            )
        return out
