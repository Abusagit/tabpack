"""Structural padding in the current TabPack backbone, independent of weight values."""


def _ns_macs(a: int, b: int) -> int:
    """Matrix multiply-accumulates in one standard quintic Muon iteration."""
    m, n = sorted((a, b))
    return 2 * m * m * n + m**3


def _counts(active, capacity):
    return {
        'active': active,
        'capacity': capacity,
        'padding_fraction': 1 - active / capacity if capacity else None,
    }


def backbone_sparsity(model) -> dict:
    """Compare logical shapes to the live padded reference, including depth masks."""
    backbone = model.backbone
    size = model.pack_size

    def widths(buffer, maximum):
        return [maximum] * size if buffer is None else buffer.tolist()

    depths = widths(backbone.n_blocks, len(backbone.blocks))
    indexed = backbone.forward_impl == 'indexed'
    layers = []
    for i, block in enumerate(backbone.blocks):
        linear = block.linear
        rows, cols = linear.weight.shape[-2:]
        inputs = widths(linear.in_features, cols)
        outputs = widths(linear.out_features, rows)
        shapes = [
            (a, b) for a, b, d in zip(inputs, outputs, depths, strict=True) if d > i
        ]
        useful = sum(a * b for a, b in shapes)
        gemm_count = len(shapes) if indexed else size
        layers.append(
            {
                'block': i,
                'active_members': len(shapes),
                'weights': _counts(useful, linear.weight.numel()),
                'gemm_macs_per_row': _counts(useful, gemm_count * rows * cols),
                'muon_macs_per_iteration': _counts(
                    sum(_ns_macs(a, b) for a, b in shapes), size * _ns_macs(rows, cols)
                ),
            }
        )
    return {
        'pack_size': size,
        'layers': layers,
        **{
            key: _counts(
                sum(layer[key]['active'] for layer in layers),
                sum(layer[key]['capacity'] for layer in layers),
            )
            for key in ('weights', 'gemm_macs_per_row', 'muon_macs_per_iteration')
        },
    }
