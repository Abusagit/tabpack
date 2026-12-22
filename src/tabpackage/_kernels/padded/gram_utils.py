"""Shared Gram Newton-Schulz constants, validation, and FLOP estimates."""

GRAM_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
GRAM_RESET_ITERATION = 2


def validate_gram_steps(steps: int) -> None:
    if not isinstance(steps, int) or not 0 <= steps <= len(GRAM_COEFFICIENTS):
        raise ValueError(
            f'Gram Newton-Schulz requires 0 to {len(GRAM_COEFFICIENTS)} steps'
        )


def estimate_newton_schulz_flops(
    gemm_flops: tuple[int, int, int], steps: int
) -> tuple[int, int]:
    validate_gram_steps(steps)
    if steps == 0:
        return 0, 0
    # A, B, C are FLOPs for X@X.T, Gram@Gram, and Gram@X, summed over members.
    # Without tiling: A=C=sum(2*m*m*n), B=sum(2*m*m*m), for oriented X[m,n].
    # Triton rounds each GEMM's M/N/K to its tile sizes before counting FLOPs.
    # For t steps and s=1+[t>reset] segments:
    # NS=t*(A+B+C), Gram=s*(A+C)+(4*t-3*s)*B
    a, b, c = gemm_flops
    segments = 1 + int(steps > GRAM_RESET_ITERATION)
    return (
        steps * (a + b + c),
        segments * (a + c) + (4 * steps - 3 * segments) * b,
    )
