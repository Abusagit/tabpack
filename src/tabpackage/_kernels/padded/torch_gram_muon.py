"""Muon with the PyTorch Gram Newton-Schulz reference.

Adapted from https://github.com/Dao-AILab/gram-newton-schulz
"""

import torch
from torch import Tensor

from tabpackage import optim

from .gram_utils import (
    GRAM_COEFFICIENTS,
    GRAM_RESET_ITERATION,
    estimate_newton_schulz_flops,
    validate_gram_steps,
)


def torch_gram_newton_schulz(X: Tensor, steps: int) -> Tensor:
    if X.ndim != 3:
        raise ValueError('Gram Newton-Schulz expects a batch of matrices')
    # Dynamo can guard a symbolic shape comparison but cannot sort SymInts.
    m, n = X.shape[-2:]
    if m > n:
        m, n = n, m
    rectangular = 2 * X.shape[0] * m * m * n
    square = 2 * X.shape[0] * m * m * m
    regular, gram = estimate_newton_schulz_flops(
        (rectangular, square, rectangular), steps
    )
    if gram >= regular:
        return optim._zeropower_via_newtonschulz5(X, steps)
    return _torch_gram_newton_schulz(X, steps)


# fmt: off
# ruff: noqa: E501
def _torch_gram_newton_schulz(X: Tensor, steps: int) -> Tensor:
    """Gram reference without dispatch, for checking the selected Triton algorithm."""
    ns_coefficients = GRAM_COEFFICIENTS[:steps]
    gram_newton_schulz_reset_iterations = {GRAM_RESET_ITERATION}
    ns_epsilon = 1e-7

    tall_skinny = X.size(-2) > X.size(-1)
    X = X.to(torch.float32)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + ns_epsilon)
    X = X.to(torch.float16)
    if steps == 0:
        return X

    if tall_skinny:
        R = X.mT @ X
    else:
        R = X @ X.mT

    batch_size = R.size(0)
    I = torch.eye(R.size(-1), device=X.device, dtype=X.dtype).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    Q = None

    for i, (a, b, c) in enumerate(ns_coefficients):
        if i in gram_newton_schulz_reset_iterations and i != 0:
            if tall_skinny:
                X = X @ Q
                R = X.mT @ X
            else:
                X = Q @ X
                R = X @ X.mT
            Q = None

        Z = torch.baddbmm(R, R, R, alpha=c, beta=b)
        if i == 0 or i in gram_newton_schulz_reset_iterations:
            Q = Z + a * I
        else:
            Q = torch.baddbmm(Q, Q, Z, beta=a)
        if i < len(ns_coefficients) - 1 and i + 1 not in gram_newton_schulz_reset_iterations:
            RZ = torch.baddbmm(R, R, Z, beta=a)
            R = torch.baddbmm(RZ, Z, RZ, beta=a)

    if tall_skinny:
        X = X @ Q
    else:
        X = Q @ X
    return X
# fmt: on


class TorchGramMuonAdamWPack(optim.MuonAdamWPack):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._zeropower_via_newtonschulz5 = (
            torch.compile(
                torch_gram_newton_schulz,
                fullgraph=True,
                options={'emulate_precision_casts': True},
            )
            if kwargs.get('compile_muon_newton_schulz')
            else torch_gram_newton_schulz
        )

    def step(self, closure=None):
        for group in self.param_groups:
            if group['muon']:
                validate_gram_steps(group['muon_newton_schulz_steps'])
        return super().step(closure)
