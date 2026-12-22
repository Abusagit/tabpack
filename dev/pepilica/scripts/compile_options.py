"""Compilation targets that remain native after installing an active adapter."""


def validate_compile_options(variant, flags, *, has_embeddings, grouped_muon):
    if variant == 'native':
        return
    if flags.get('compile_model'):
        raise ValueError('Whole-model compilation is unsupported with active routing')
    if flags.get('compile_model_numerical_embeddings') and not has_embeddings:
        raise ValueError('Embedding compilation requires numerical embeddings')
    if variant == 'active_grouped_first' and (
        flags.get('compile_model_first_block')
        or flags.get('compile_optimizer_muon_newton_schulz')
    ):
        raise ValueError(
            'The grouped first block bypasses native first-block and Muon '
            'compilation. Use active_square_matrices_only for these targets.'
        )
    if grouped_muon and flags.get('compile_optimizer_muon_newton_schulz'):
        raise ValueError('Grouped cuBLAS Muon cannot use compiled Newton-Schulz')
