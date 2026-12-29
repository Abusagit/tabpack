"""Connect the active-only MLP to native TabPack training and evaluation."""

from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import nn

from tabpack_experimental.active_fixed_slot import ActiveFixedSlotMLP
from tabpack_experimental.compact_embeddings import CompactCosine
from tabpack_experimental.fixed_slot_matrix import FeatureColumnTransfer
from tabpack_experimental.grouped_fixed_optimizer import GroupedFixedMuonAdamW
from tabpack_experimental.grouped_head import GroupedHead
from tabpack_experimental.transfers import ActivationTransfer, _Pack, _Unpack
from tabpackage import nn as pack_nn


def move_training_pack(model, device, *, grouped_first, move):
    """Transfer the native parts of a newly initialized CPU pack to CUDA.

    Leave grouped weights on the host from the start. Biases move normally
    because they share a native optimizer group with the head at construction.
    """
    weights = []
    try:
        for block in model.backbone.blocks[int(not grouped_first) :]:
            linear = block.linear
            weights.append((linear, linear.weight))
            linear.weight = None
        return move(model, device)
    finally:
        for linear, weight in weights:
            linear.weight = weight


@dataclass
class _Layer:
    block: nn.Module
    native: nn.Module
    is_input: bool
    optimizer: GroupedFixedMuonAdamW


class ActiveTabPackBackend:
    """Group the hidden layers and optionally the input and output operations.

    ``ids`` is the runner's mutable list of surviving original candidate IDs.
    Grouped layers use compact CUDA parameters. Their native parameter packs
    can be released after initialization when compact checkpoints are enabled.
    """

    def __init__(
        self,
        model,
        optimizer,
        ids,
        hyperparameters,
        *,
        grouped_first=True,
        compact_embeddings=False,
        direct_input=None,
        grouped_head=False,
        cached_head_tiles=False,
        reclaim_threshold=None,
        rectangular_epilogue='separate',
        square_epilogue='separate',
        first_optimizer_tile=64,
        newton_schulz_algorithm='standard',
        gram_split_k=1,
    ):
        if not grouped_first and (
            first_optimizer_tile,
            newton_schulz_algorithm,
            gram_split_k,
        ) != (64, 'standard', 1):
            raise ValueError('First optimizer options require the grouped first block')
        if not grouped_first and rectangular_epilogue != 'separate':
            raise ValueError('Fused epilogues require the grouped first block')
        first_optimizer = {
            'tile': first_optimizer_tile,
            'newton_schulz_algorithm': newton_schulz_algorithm,
            'gram_split_k': gram_split_k,
        }
        if cached_head_tiles and not grouped_head:
            raise ValueError('Cached head tiles require the grouped head')
        self.cached_head_tiles = cached_head_tiles
        if (compact_embeddings or grouped_head) and not grouped_first:
            raise ValueError('Compact boundaries require the grouped first layer')
        if (
            compact_embeddings
            and type(model.num_module) is not pack_nn.CosineEmbeddingsPack
        ):
            raise ValueError('Compact embeddings require CosineEmbeddingsPack')
        can_use_direct = grouped_first and model.num_module is None
        if direct_input and not can_use_direct:
            raise ValueError('Direct input requires a grouped, unembedded first layer')
        self.compact_embeddings, self.grouped_head = compact_embeddings, grouped_head
        self.embedding_calls = self.head_calls = 0
        self.model, self.optimizer, self.ids = model, optimizer, ids
        self.grouped_first = bool(grouped_first)
        if reclaim_threshold is not None and not 0 < reclaim_threshold <= 1:
            raise ValueError('Expected a reclaim threshold in (0, 1]')
        self.reclaim_threshold = reclaim_threshold
        self.reclaims = 0
        backbone = model.backbone
        if any(not isinstance(b.activation, nn.ReLU) for b in backbone.blocks):
            raise ValueError('The active TabPack adapter requires ReLU blocks')
        self.widths = tuple(int(h['model']['d_block']) for h in hyperparameters)
        self.depths = tuple(int(h['model']['n_blocks']) - 1 for h in hyperparameters)
        self.dropout = tuple(float(h['model']['dropout']) for h in hyperparameters)
        first = backbone.blocks[0].linear
        self.output_width = first.max_out_features
        self.input_widths = (
            tuple(
                [first.max_in_features] * len(ids)
                if first.in_features is None
                else first.in_features.tolist()
            )
            if self.grouped_first
            else None
        )
        self.embedding_widths = (
            None
            if model.num_module is None
            else tuple(
                [model.num_module.max_d_embedding] * len(ids)
                if model.num_module.d_embedding is None
                else model.num_module.d_embedding.tolist()
            )
        )
        self.mlp = ActiveFixedSlotMLP(
            self.widths,
            depths=self.depths,
            input_widths=self.input_widths,
            rectangular_epilogue=rectangular_epilogue,
            square_epilogue=square_epilogue,
            device='meta',
            dtype=torch.float32,
            dropout=self.dropout,
            tile=64,
        )
        eligible = (
            can_use_direct
            and not self.mlp.input_layer.square
            and all(width == first.max_in_features for width in self.input_widths)
        )
        if direct_input and not eligible:
            raise ValueError(
                'Direct input requires a rectangular layer with uniform input widths'
            )
        self.direct_input = eligible if direct_input is None else direct_input
        self.direct_input_calls = 0
        self.layers = []
        pairs = [
            (block, backbone.blocks[i + 1].linear)
            for i, block in enumerate(self.mlp.blocks)
            if block.slot_ids
        ]
        if self.grouped_first:
            pairs.insert(0, (self.mlp.input_layer, first))
        device = model.output.weight.device
        grouped = backbone.blocks[int(not self.grouped_first) :]
        native_parameters = {p for b in grouped for p in b.linear.parameters()}
        columns = self._columns() if self.grouped_first else None
        with torch.no_grad():
            for block, native in pairs:
                is_input = block is self.mlp.input_layer
                pieces, biases = [], []
                for i in block.slot_ids:
                    h, d = block.shapes[i]
                    value = native.weight[i, :h]
                    value = (
                        value.index_select(
                            1, torch.tensor(columns[i], device=value.device)
                        )
                        if is_input
                        else value[:, :d]
                    )
                    pieces.append(value.reshape(-1))
                    biases.append(native.bias[i, :h])
                block.weight = nn.Parameter(torch.cat(pieces).to(device))
                block.bias = nn.Parameter(torch.cat(biases).to(device))
                grouped_optimizer = GroupedFixedMuonAdamW(
                    block.weight,
                    block.bias,
                    block.parameter_shapes,
                    **(first_optimizer if is_input else {'tile': 64}),
                    **{
                        k: [hyperparameters[i]['optimizer'][k] for i in block.slot_ids]
                        for k in ('muon_lr', 'adamw_lr', 'weight_decay')
                    },
                )
                self.layers.append(_Layer(block, native, is_input, grouped_optimizer))
        for group in optimizer.param_groups:
            group['params'] = [p for p in group['params'] if p not in native_parameters]
        optimizer.param_groups[:] = [g for g in optimizer.param_groups if g['params']]
        # Keep ParameterPack shapes and keys intact for native checkpointing.
        # Also offload unused trailing blocks when max_n_blocks exceeds all depths.
        for b in grouped:
            for name, parameter in list(b.linear.named_parameters()):
                host = type(parameter)(parameter.detach().cpu(), requires_grad=False)
                setattr(b.linear, name, host)
        self._mirror_types = {}
        self.original_remove = model.remove
        model.remove = self._remove_members
        self._save_hook = backbone.register_state_dict_pre_hook(self._before_save)
        self.original_model_forward = model.forward
        if compact_embeddings or grouped_head:
            model.forward = self._forward_model
        self.original_forward = backbone.forward
        self.original_step, self.original_zero = optimizer.step, optimizer.zero_grad
        self.cache, self.input_transfers = OrderedDict(), OrderedDict()
        self.cached_ids = None
        self.calls = self.fallback_calls = self.rebuilds = self.syncs = 0
        self.dirty = False
        backbone.forward, optimizer.step, optimizer.zero_grad = (
            self.forward,
            self.step,
            self.zero_grad,
        )

    def _columns(self):
        count = self.model._n_numerical_features
        cats = sum(self.model._categorical_cardinalities)
        if self.embedding_widths is None:
            return [list(range(count + cats)) for _ in self.widths]
        maximum = self.model.num_module.max_d_embedding
        return [
            [feature * maximum + j for feature in range(count) for j in range(width)]
            + list(range(count * maximum, count * maximum + cats))
            for width in self.embedding_widths
        ]

    @property
    def grouped_optimizers(self):
        return [layer.optimizer for layer in self.layers]

    def release_host_mirrors(self):
        """Leave shape-only attributes for LinearPack's width and pack-size queries."""
        for b in self.model.backbone.blocks[int(not self.grouped_first) :]:
            linear = b.linear
            for name in ('weight', 'bias'):
                p = getattr(linear, name)
                self._mirror_types[linear, name] = type(p)
                # Unregistered metadata is ignored by native removal and device moves.
                delattr(linear, name)
                setattr(linear, name, torch.empty_like(p, device='meta'))

    def _restore_host_mirrors(self):
        for (linear, name), cls in self._mirror_types.items():
            value = torch.zeros_like(getattr(linear, name), device='cpu')
            setattr(linear, name, cls(value, requires_grad=False))
        self._mirror_types.clear()
        self.dirty = True

    def _remove_members(self, *, pack_idx):
        if not self._mirror_types:
            # CPU indices work for both checkpoint mirrors and the CUDA head.
            return self.original_remove(pack_idx=pack_idx.cpu())
        mapping = self.original_remove(pack_idx=pack_idx)
        for linear, name in self._mirror_types:
            shape = getattr(linear, name)
            setattr(linear, name, shape[: len(shape) - len(pack_idx)])
        return mapping

    @torch.no_grad()
    def reclaim_inactive(self):
        """Called only after native pruning, with permanent survivor IDs."""
        if self.reclaim_threshold is None:
            return
        from tabpack_experimental.reclaim import shrink_layer

        active = set(self.ids)
        # Iterate backwards so an empty block can leave the optimizer list.
        for j in reversed(range(len(self.layers))):
            layer = self.layers[j]
            block = layer.block
            keep = tuple(i for i in block.slot_ids if i in active)
            live = sum(h * d for h, d in (block.shapes[i] for i in keep))
            total = block.weight.numel()
            if total - live < self.reclaim_threshold * total:
                continue
            updated = shrink_layer(block, layer.optimizer, keep)
            if updated is None:
                del self.layers[j]
            else:
                layer.optimizer = updated
            self.reclaims += 1

    def _before_save(self, module, prefix, keep_vars):
        self.sync()

    @torch.inference_mode(False)
    def prepare(self, batch, device, ids=None):
        current = tuple(self.ids)
        if self.cached_ids != current:
            self.cache.clear()
            self.input_transfers.clear()
            self.cached_ids = current
        ids = current if ids is None else ids
        key = (ids, batch, device)
        if key not in self.cache:
            self.cache[key] = ActivationTransfer(
                [(batch, self.widths[i]) for i in ids],
                (len(ids), batch, self.output_width),
                device,
                cached_head_tiles=self.cached_head_tiles,
            )
            self.rebuilds += 1
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def _route(self, pack_idx):
        ids = tuple(self.ids)
        if pack_idx is None:
            return ids
        pack_nn.check_pack_idx(pack_idx, len(ids))
        if self.model.backbone.training and torch.is_grad_enabled():
            raise ValueError('Use routed candidate IDs for training')
        return tuple(ids[i] for i in pack_idx.tolist())

    def _features(self, ids, device):
        if ids not in self.input_transfers:
            with torch.inference_mode(False):
                self.input_transfers[ids] = FeatureColumnTransfer(
                    self._columns(),
                    ids,
                    device=device,
                    numerical_width=(
                        self.model._n_numerical_features
                        * self.model.num_module.max_d_embedding
                        if self.compact_embeddings
                        else None
                    ),
                )
            if len(self.input_transfers) > 32:
                self.input_transfers.popitem(last=False)
        self.input_transfers.move_to_end(ids)
        return self.input_transfers[ids]

    def _first_input(self, x, ids, dtype):
        if self.direct_input:
            self.direct_input_calls += 1
            return x.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()
        return self._features(ids, x.device).pack(x, dtype)

    def _hidden(self, compact, ids):
        if self.mlp.training != self.model.backbone.training:
            self.mlp.train(self.model.backbone.training)
        self.calls += 1
        return self.mlp(compact, ids)

    @staticmethod
    def _can_route(ids, dtype):
        return dtype in (torch.float16, torch.bfloat16) and len(set(ids)) == len(ids)

    def _forward_model(self, x_num, x_cat, pack_idx=None):
        model = self.model
        ids = self._route(pack_idx)
        if (
            not torch.is_autocast_enabled('cuda')
            or not self._can_route(ids, torch.get_autocast_dtype('cuda'))
            or (x_num is None) != (model._n_numerical_features == 0)
            or (x_cat is None) != (model.cat_module is None)
            or (x_num is not None and x_num.dtype != torch.float32)
        ):
            return self.original_model_forward(x_num, x_cat, pack_idx)
        dtype = torch.get_autocast_dtype('cuda')
        num = None if x_num is None else model.pack_view(x_num, pack_idx)
        cat = (
            None
            if x_cat is None
            else model.pack_view(model.cat_module(x_cat).float(), pack_idx)
        )
        source = num if num is not None else cat
        transfer = self.prepare(source.size(1), source.device, ids)
        module = model.num_module
        if self.compact_embeddings:
            compact = CompactCosine.apply(
                num,
                cat,
                pack_nn._get_tensor_pack(module.weight, pack_idx),
                pack_nn._get_tensor_pack(module.bias, pack_idx),
                pack_nn._get_tensor_pack(module.elementwise_affine_weight, pack_idx),
                pack_nn._get_tensor_pack(module.elementwise_affine_bias, pack_idx),
                self._features(ids, source.device),
                dtype,
            )
            self.embedding_calls += 1
        else:
            if module is not None:
                num = module(num, pack_idx).flatten(-2)
            features = [x for x in (num, cat) if x is not None]
            compact = self._first_input(
                features[0] if len(features) == 1 else torch.cat(features, dim=-1),
                ids,
                dtype,
            )
            del features, num
        output = self._hidden(compact, ids)
        if self.grouped_head:
            self.head_calls += 1
            return GroupedHead.apply(
                output,
                pack_nn._get_tensor_pack(model.output.weight, pack_idx),
                pack_nn._get_tensor_pack(model.output.bias, pack_idx),
                transfer,
            )
        return model.output(_Unpack.apply(output, transfer), pack_idx)

    def forward(self, x, pack_idx=None):
        backbone = self.model.backbone
        ids = self._route(pack_idx)
        if not self.grouped_first:
            x = backbone.blocks[0](x, pack_idx)
            if not max(self.depths):
                return x
        dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        if not backbone.training and not self._can_route(ids, dtype):
            # Triton routes require unique slots and half-precision activations.
            return self._evaluate_members(x, ids)
        transfer = self.prepare(x.shape[1], x.device, ids)
        if self.grouped_first:
            compact = self._first_input(x, ids, dtype)
        else:
            compact = _Pack.apply(x, transfer, dtype)
        output = self._hidden(compact, ids)
        return _Unpack.apply(output, transfer)

    @staticmethod
    def _views(block, weight, bias):
        wo = bo = 0
        for i, (h, d) in zip(block.slot_ids, block.parameter_shapes, strict=True):
            yield i, (weight[wo : wo + h * d].view(h, d), bias[bo : bo + h])
            wo += h * d
            bo += h

    def _evaluate_members(self, x, ids):
        self.fallback_calls += 1
        columns = self._columns() if self.grouped_first else None
        layers = [
            dict(self._views(layer.block, layer.block.weight, layer.block.bias))
            for layer in self.layers
        ]
        out = []
        for row, i in enumerate(ids):
            h = self.widths[i]
            y = x[row, :, columns[i]] if columns is not None else x[row, :, :h]
            for layer in layers:
                if i in layer:
                    y = nn.functional.linear(y, *layer[i]).relu()
            out.append(nn.functional.pad(y, (0, self.output_width - h)))
        return torch.stack(out)

    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Validate every routed layer before the native head or any block updates.
        updates = []
        for layer in self.layers:
            slots = layer.block.slot_index
            active = tuple(slots[i] for i in self.ids if i in slots)
            update = layer.optimizer.prepare_step(active)
            if update is not None:
                updates.append(update)

        result = self.original_step()
        # An exception in a later kernel must not hide earlier writes from sync().
        self.dirty = True
        for update in updates:
            update()
        return result if closure is None else loss

    def zero_grad(self, set_to_none=True):
        result = self.original_zero(set_to_none=set_to_none)
        for layer in self.layers:
            layer.optimizer.zero_grad(set_to_none=set_to_none)
        return result

    @torch.no_grad()
    def sync(self):
        if self._mirror_types:
            self._restore_host_mirrors()
        if not self.dirty:
            return
        columns = self._columns() if self.grouped_first else None
        for layer in self.layers:
            block, native = layer.block, layer.native
            # Transfer each compact tensor once, then scatter on the host.
            views = dict(self._views(block, block.weight.cpu(), block.bias.cpu()))
            for local, i in enumerate(self.ids):
                if i not in views:
                    continue
                weight, bias = views[i]
                h, d = weight.shape
                if layer.is_input:
                    native.weight[local, :h].index_copy_(
                        1, torch.tensor(columns[i]), weight
                    )
                else:
                    native.weight[local, :h, :d].copy_(weight)
                native.bias[local, :h].copy_(bias)
        self.dirty = False
        self.syncs += 1

    def remove(self, *, discard=False):
        """Restore a native CPU model without allocating a padded CUDA backbone.

        Use discard=True only when the training object is being destroyed.
        Grouped parameters and state are not reattached to the native optimizer.
        Build a new optimizer before resuming native training.
        """
        if not discard:
            self.sync()
        self._save_hook.remove()
        self.model.remove = self.original_remove
        if self.compact_embeddings or self.grouped_head:
            self.model.forward = self.original_model_forward
        self.model.backbone.forward = self.original_forward
        if not discard:
            self.model.cpu()
            for b in self.model.backbone.blocks[int(not self.grouped_first) :]:
                b.linear.requires_grad_(True)
        self.optimizer.step, self.optimizer.zero_grad = (
            self.original_step,
            self.original_zero,
        )
        self.cache.clear()
        self.input_transfers.clear()
