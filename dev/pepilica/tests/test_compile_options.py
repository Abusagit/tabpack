import pytest

from dev.pepilica.scripts.compile_options import validate_compile_options


def test_native_targets():
    flags = {
        'compile_model_numerical_embeddings': True,
        'compile_model_first_block': True,
        'compile_optimizer_muon_newton_schulz': True,
    }
    validate_compile_options(
        'active_square_matrices_only', flags, has_embeddings=True, grouped_muon=False
    )
    validate_compile_options(
        'active_grouped_first',
        {'compile_model_numerical_embeddings': True},
        has_embeddings=True,
        grouped_muon=False,
    )


@pytest.mark.parametrize(
    'flag,variant',
    [
        ('compile_model', 'active_square_matrices_only'),
        ('compile_model', 'active_grouped_first'),
        ('compile_model_first_block', 'active_grouped_first'),
        ('compile_optimizer_muon_newton_schulz', 'active_grouped_first'),
        ('compile_optimizer_muon_newton_schulz', 'active_square_matrices_only'),
        ('compile_model_numerical_embeddings', 'active_grouped_first'),
    ],
)
def test_incompatible_targets(flag, variant):
    with pytest.raises(ValueError):
        validate_compile_options(
            variant, {flag: True}, has_embeddings=False, grouped_muon=True
        )
