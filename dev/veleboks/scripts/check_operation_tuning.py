"""Independent shapes, shared inputs and 3-step model checks for tuned ops."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from common.run import setup_torch
    from dev.veleboks.scripts import check_h3_fused as check
    from dev.veleboks.hypotheses import h3_fused, h3_tuned, embedding_warp
    setup_torch({})
    class Selected:
        @staticmethod
        def apply(*inputs):
            return h3_tuned.first(*inputs, candidate='best_mix')
    check.FusedFirst = Selected
    check.GRAD_TOL = 1e-5
    h3_fused.FusedFirst = Selected
    result = {
        'fused_cases': [
            check.first_case(2, 19, 7, 8, 32, 5),
            check.first_case(2, 31, 11, 4, 48, 0, True),
            check.first_case(2, 16, 612, 32, 512, 477, frequency=3.184537808988764),
        ],
        'fused_model': check.model_case(),
    }
    variant = embedding_warp.make_variant('gl_r64_e32_w4_bt32')
    def standalone(model, xn, xc):
        module = model.num_module
        original = module.forward
        def forward(x, pack_idx=None):
            assert pack_idx is None
            return variant(x, module.weight, module.bias,
                           module.elementwise_affine_weight,
                           module.elementwise_affine_bias, module.d_embedding)
        module.forward = forward
        try:
            return model(xn, xc)
        finally:
            module.forward = original
    check.fused_tabpack_forward = standalone
    result['standalone_model'] = check.model_case()
    result['math_flags'] = {'allow_tf32':torch.backends.cuda.matmul.allow_tf32,'allow_bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
    result['torch'] = str(torch.__version__)
    result['passed'] = all(step['gradient_max_relative_l2'] < .05 for name in ('fused_model','standalone_model') for step in result[name]['steps'])
    out = Path('../output/tuned-correctness.json')
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)
    assert result['passed'], 'Full small-model gradient gate failed'


if __name__ == '__main__':
    main()
