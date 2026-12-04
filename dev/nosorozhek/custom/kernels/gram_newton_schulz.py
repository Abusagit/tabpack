"""Gram Newton-Schulz orthogonalization using grouped GEMMs."""

from __future__ import annotations

import torch
from torch import Tensor

from ..gram_utils import (
    GRAM_COEFFICIENTS,
    GRAM_RESET_ITERATION,
    estimate_newton_schulz_flops,
)
from .newton_schulz import NewtonSchulz


class GramNewtonSchulz(NewtonSchulz):
    """Orthogonalize by iterating on the smaller symmetric Gram matrix."""

    @torch._dynamo.disable
    def __call__(self, update: Tensor, steps: int) -> Tensor:
        regular_flops, gram_flops = estimate_newton_schulz_flops(
            self.gemm_flops, steps
        )
        if update.ndim != 3:
            raise ValueError('Gram Newton-Schulz expects a batch of matrices')
        if gram_flops >= regular_flops:
            return super().__call__(update, steps)
        x = update.float()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        x = x.half()
        if self.transpose:
            x = x.mT
        if steps == 0:
            return x.mT if self.transpose else x

        count, rows, columns = x.shape
        gram = x.new_zeros(count, rows, rows)
        q = x.new_zeros(count, rows, rows)
        q_next = x.new_zeros(count, rows, rows)
        z = x.new_zeros(count, rows, rows)
        rz = x.new_zeros(count, rows, rows)
        result = x.new_zeros(count, rows, columns)
        eye = torch.eye(rows, device=x.device, dtype=x.dtype).expand(count, -1, -1)

        self._gemm(x, x.mT, z, gram, 0)

        for step, (a, b, c) in enumerate(GRAM_COEFFICIENTS[:steps]):
            if step == GRAM_RESET_ITERATION:
                self._gemm(q.mT if self.transpose else q, x, x, result, 2)
                x, result = result, x
                self._gemm(x, x.mT, z, gram, 0)

            self._gemm(gram, gram, gram, z, 1, alpha=c, beta=b)
            if step in (0, GRAM_RESET_ITERATION):
                q.copy_(z + a * eye)
            else:
                self._gemm(q, z, q, q_next, 1, alpha=1.0, beta=a)
                q, q_next = q_next, q

            if step + 1 < steps and step + 1 != GRAM_RESET_ITERATION:
                self._gemm(gram, z, gram, rz, 1, beta=a)
                self._gemm(z, rz, rz, gram, 1, beta=a)

        self._gemm(q.mT if self.transpose else q, x, x, result, 2)
        x = result
        return x.mT if self.transpose else x


class ReplayGram(GramNewtonSchulz):
    """Replay the updates selected for Gram by the existing FLOP heuristic."""

    def __init__(self, module, device, options):
        super().__init__(module, device, options)
        self._capture = None

    def __call__(self, update: Tensor, steps: int) -> Tensor:
        standard, gram = estimate_newton_schulz_flops(self.gemm_flops, steps)
        if gram >= standard:
            return super().__call__(update, steps)
        with torch.cuda.device(update.device):
            if steps == 0 or torch.cuda.is_current_stream_capturing():
                return super().__call__(update, steps)
            current = torch.cuda.current_stream()
            key = (update.dtype, steps, current.cuda_stream)
            if self._capture is None or self._capture[0] != key:
                self._capture = None
                buf = update.contiguous().clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    super().__call__(buf, steps)  # Compile before capture.
                current.wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = super().__call__(buf, steps)
                self._capture = (key, graph, buf, output)
            else:
                self._capture[2].copy_(update)
            _, graph, _, output = self._capture
            graph.replay()
            return output
