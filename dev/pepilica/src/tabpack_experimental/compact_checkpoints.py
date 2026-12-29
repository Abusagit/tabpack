"""Compact CPU snapshots for the active training runner."""

from itertools import groupby

import torch

import tabpackage._training as training


def _copy_selected_rows(block, pieces):
    """Copy consecutive selected slots as CPU views without a CUDA staging buffer."""
    wo = bo = 0
    slots = zip(block.slot_ids, block.parameter_shapes, strict=True)
    for selected, run in groupby(slots, key=lambda slot: slot[0] in pieces):
        ids, shapes = zip(*run, strict=True)
        weights = [h * d for h, d in shapes]
        biases = [h for h, _ in shapes]
        end_w, end_b = wo + sum(weights), bo + sum(biases)
        if selected:
            w = block.weight[wo:end_w].cpu().split(weights)
            b = block.bias[bo:end_b].cpu().split(biases)
            for i, weight, bias in zip(ids, w, b, strict=True):
                pieces[i].extend((weight, bias))
        wo, bo = end_w, end_b


class CompactCheckpoints:
    """Store one independent flat tensor per retained (model ID, step)."""

    def __init__(self, backend):
        self.rows = {}
        self.columns = (
            tuple(torch.tensor(c, device='cpu') for c in backend._columns())
            if backend.grouped_first
            else None
        )
        self.widths = backend.widths
        self.depths = backend.depths
        self.shapes = {
            layer: tuple(block.linear.weight.shape[1:])
            for layer, block in enumerate(backend.model.backbone.blocks)
            if layer or backend.grouped_first
        }

    @property
    def nbytes(self):
        return sum(row.nbytes for row in self.rows.values())

    @torch.no_grad()
    def retain(self, backend, required, best, latest):
        # Some members' best checkpoints are still in the live training state
        # and have not yet entered the native ensemble checkpoint store.
        keep = required.union(best)
        missing = keep.difference(self.rows)
        if not missing.issubset(latest):
            raise RuntimeError(
                'Cannot reconstruct an earlier checkpoint from live weights'
            )
        self.rows = {k: v for k, v in self.rows.items() if k in keep}
        if not missing:
            return

        pieces = {key.id: [] for key in missing}
        for layer in backend.layers:
            _copy_selected_rows(layer.block, pieces)
        # Each retained row owns its CPU storage independently of the copied spans.
        for key in missing:
            parts = pieces[key.id]
            self.rows[key] = torch.cat(parts) if parts else torch.empty(0)

    def expand(self, state, keys):
        """Reconstruct only requested native rows, preserving order and repeats."""
        if not self.shapes:
            return
        device = next(iter(state.values())).device
        offsets = [0] * len(keys)
        for layer, (height, width) in self.shapes.items():
            weight = torch.zeros(len(keys), height, width, dtype=torch.float32)
            bias = torch.zeros(len(keys), height, dtype=torch.float32)
            for local, key in enumerate(keys):
                i = key.id
                if layer > self.depths[i]:
                    continue
                h = self.widths[i]
                columns = self.columns[i] if layer == 0 else None
                d = len(columns) if columns is not None else h
                row = self.rows[key]
                start = offsets[local]
                end = start + h * d
                value = row[start:end].view(h, d)
                if columns is None:
                    weight[local, :h, :d].copy_(value)
                else:
                    weight[local, :h].index_copy_(1, columns, value)
                bias[local, :h].copy_(row[end : end + h])
                offsets[local] = end + h
            name = f'backbone.blocks.{layer}.linear'
            state[f'{name}.weight'] = weight.to(device)
            state[f'{name}.bias'] = bias.to(device)


class CompactTrainedTabPack(training.TrainedTabPack):
    """Expose native state dictionaries and predictors after runner teardown."""

    def __init__(self, *, compact, **kwargs):
        super().__init__(**kwargs)
        self._compact = compact

    @property
    def compact_bytes(self):
        return self._compact.nbytes

    def _load_model_state_dicts(self, *, model_ids, model_steps):
        state = super()._load_model_state_dicts(
            model_ids=model_ids, model_steps=model_steps
        )
        keys = training.ModelCheckpointKeys(ids=model_ids, steps=model_steps)
        self._compact.expand(state, keys.tolist())
        return state
