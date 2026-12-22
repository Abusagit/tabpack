"""Run rectangular Muon's Newton-Schulz polynomial in Gram space."""

import torch
import triton
import triton.language as tl

from tabpackage._kernels.active.optimizer_kernels import MUON_NS_COEFFICIENTS

_RESTART = 2
_DIAGONAL_BLOCK = 1024


@triton.jit
def _initialize_q(Z, Q, Descriptors, Tasks, A: tl.constexpr, BLOCK: tl.constexpr):
    # Rectangular optimizer descriptors store (weight offset, H, D, bias offset,
    # Gram offset, norm partial offset, norm partial count).
    task = Tasks + 2 * tl.program_id(0)
    d = Descriptors + 7 * tl.load(task)
    width = tl.minimum(tl.load(d + 1), tl.load(d + 2))
    offset = tl.load(d + 4)
    j = tl.load(task + 1) + tl.arange(0, BLOCK)
    valid = j < width * width
    z = tl.load(Z + offset + j, valid, 0).to(tl.float32)
    tl.store(Q + offset + j, z + tl.where(j // width == j % width, A, 0), valid)


class GramNewtonSchulz:
    """Iterate on the smaller Gram matrix, restarting after two iterations."""

    def __init__(self, shapes, descriptors, scratch):
        self.shapes = shapes
        self.descriptors = descriptors
        self.q = torch.empty_like(scratch)
        self.spare = torch.empty_like(scratch)

    def make_tasks(self, active):
        tasks = [
            (i, j)
            for i in active
            for j in range(0, min(self.shapes[i]) ** 2, _DIAGONAL_BLOCK)
        ]
        return torch.tensor(tasks, device=self.q.device, dtype=torch.int64).reshape(
            -1, 2
        )

    def run(self, x, y, r, z, *, tasks, form_gram, square, product, steps):
        if steps == 0:
            return x
        a, b, c = MUON_NS_COEFFICIENTS
        # With R = X X^T and P = aI + bR + cR**2, update R as P R P and
        # accumulate P into Q. Apply Q to X only at a segment boundary.
        first_segment = min(steps, _RESTART)
        segments = (first_segment, steps - first_segment)
        for length in segments:
            if length == 0:
                continue
            form_gram(x, x, r)
            q, spare = self.q, self.spare
            for i in range(length):
                square.run(r, r, z, addend=r, alpha=c, beta=b)
                if i == 0:
                    _initialize_q[(len(tasks),)](
                        z,
                        q,
                        self.descriptors,
                        tasks,
                        a,
                        _DIAGONAL_BLOCK,
                    )
                else:
                    square.run(q, z, spare, addend=q, beta=a)
                    q, spare = spare, q
                if i + 1 < length:
                    # The buffer that does not contain Q can hold R @ P.
                    square.run(r, z, spare, addend=r, beta=a)
                    square.run(spare, z, r, addend=spare, beta=a)
            product.run(q, x, y)
            x, y = y, x
        return x
