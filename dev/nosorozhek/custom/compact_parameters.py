"""Compact parameter storage and local adapters for TabPack pack operations."""

import contextlib
import itertools
from weakref import ref

import torch

from tabpackage import nn, optim

from .kernels.compact_layout import MatrixLayout, UnpackData


def parameter_layout(p):
    layout = getattr(p, '_compact_layout', None)
    if layout is not None and layout.device != p.device:
        with torch.inference_mode(False):
            p._compact_layout = layout = layout.with_device(p.device)
    return layout


def pack_size(p):
    layout = parameter_layout(p)
    return p.shape[nn.PACK_DIM] if layout is None else layout.count


def _new_parameter(data, layout, requires_grad=True):
    p = nn.ParameterPack(data, requires_grad=requires_grad)
    p._compact_layout = layout
    return p


@torch.no_grad()
def pack_parameter(dense, shapes, *, alignment=8):
    layout = MatrixLayout(shapes, dense.device, alignment=alignment)
    p = _new_parameter(dense.new_zeros(layout.numel), layout, dense.requires_grad)
    for i, (rows, cols) in enumerate(layout.shapes):
        layout.matrix(p, i).copy_(dense[i, :rows, :cols])
    return p


@torch.no_grad()
def set_parameter_rows(p, shapes, indices, source):
    layout = parameter_layout(p)
    shapes = tuple(shapes)
    if layout.shapes != shapes:
        new_layout = MatrixLayout(shapes, p.device, alignment=layout.alignment)
        new = _new_parameter(p.new_zeros(new_layout.numel), new_layout, p.requires_grad)
        previous = getattr(p, '_compact_previous', None)
        new._compact_previous = (
            previous if previous is not None and previous() is not None else ref(p)
        )
        selected = set(indices)
        for i in range(layout.count):
            if i not in selected:
                new_layout.matrix(new, i).copy_(layout.matrix(p, i))
        p, layout = new, new_layout
    for i, value in zip(indices, source):
        rows, cols = shapes[i]
        layout.matrix(p, i).copy_(value[:rows, :cols])
    return p


def dense_parameter(p, rows, cols, pack_idx=None):
    layout = parameter_layout(p)
    if p.is_cuda and pack_idx is None:
        return UnpackData.apply(p, layout, (layout.count, rows, cols))
    indices = range(layout.count) if pack_idx is None else pack_idx.tolist()
    if not len(indices):
        return p.new_empty((0, rows, cols))
    return torch.stack(
        [
            torch.nn.functional.pad(
                layout.matrix(p, i % layout.count),
                (
                    0,
                    cols - layout.shapes[i % layout.count][1],
                    0,
                    rows - layout.shapes[i % layout.count][0],
                ),
            )
            for i in indices
        ]
    )


class CompactParameterModule:
    def _packed_parameters(self):
        return {
            name: p
            for name, p in self.named_parameters(recurse=False)
            if parameter_layout(p) is not None
        }

    def _pack_compact_parameters(self, *, alignment):
        install_pack_support()
        for name, p in self.named_parameters(recurse=False):
            setattr(
                self,
                name,
                pack_parameter(
                    p[:, None] if p.ndim == 2 else p,
                    self._compact_shapes(name),
                    alignment=alignment,
                ),
            )

    def _dense(self, name, pack_idx=None):
        p = getattr(self, name)
        shape = self._dense_shape(name)
        if len(shape) == 1:
            return dense_parameter(p, 1, shape[0], pack_idx).squeeze(1)
        return dense_parameter(p, *shape, pack_idx)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        for name in self._packed_parameters():
            value = self._dense(name)
            destination[prefix + name] = value if keep_vars else value.detach()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        parameters = self._packed_parameters()
        if not parameters:
            return super()._load_from_state_dict(
                state_dict, prefix, local_metadata, *args
            )
        with torch.no_grad():
            try:
                for name, p in parameters.items():
                    setattr(
                        self,
                        name,
                        nn.ParameterPack(
                            self._dense(name), requires_grad=p.requires_grad
                        ),
                    )
                super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
                for name, p in parameters.items():
                    value = state_dict.get(prefix + name)
                    dense = getattr(self, name)
                    if isinstance(value, torch.Tensor) and value.shape == dense.shape:
                        parameters[name] = set_parameter_rows(
                            p,
                            self._compact_shapes(name),
                            list(range(self.pack_size)),
                            dense[:, None] if dense.ndim == 2 else dense,
                        )
            finally:
                for name, p in parameters.items():
                    setattr(self, name, p)

    def _load_from_state_dict_at(self, state_dict, prefix, *, pack_idx, state_dict_idx):
        parameters = self._packed_parameters()
        if not parameters:
            return super()._load_from_state_dict_at(
                state_dict, prefix, pack_idx=pack_idx, state_dict_idx=state_dict_idx
            )
        with torch.no_grad():

            def selected_value(name, shape):
                value = state_dict[prefix + name]
                if not isinstance(value, torch.Tensor):
                    raise TypeError('State dictionary values must be tensors')
                if value.shape[1:] != shape or value.ndim != len(shape) + 1:
                    raise ValueError(
                        'The source and destination tensors have incompatible shapes'
                    )
                if state_dict_idx is None:
                    if value.shape[nn.PACK_DIM] != len(pack_idx):
                        raise ValueError(
                            'The state dictionary contains a different number of pack members'
                            ' than the destination selection'
                        )
                    return value
                return value[state_dict_idx]

            buffers = {
                name: buf
                for name, buf in self.named_buffers(recurse=False)
                if name not in self._non_persistent_buffers_set
            }
            values = {
                name: selected_value(name, self._dense_shape(name))
                for name in parameters
            }
            buffer_values = {
                name: selected_value(name, buf.shape[1:])
                for name, buf in buffers.items()
            }
            indices = [i % self.pack_size for i in pack_idx.tolist()]
            for name, buf in buffers.items():
                if not isinstance(buf, nn.BufferPack):
                    raise TypeError(
                        'The module contains a buffer that does not support pack operations'
                    )
                buf[pack_idx] = buffer_values[name]
            for name, p in parameters.items():
                source = values[name]
                setattr(
                    self,
                    name,
                    set_parameter_rows(
                        p,
                        self._compact_shapes(name),
                        indices,
                        source[:, None] if source.ndim == 2 else source,
                    ),
                )

    def _compact_layouts(self):
        return {
            name: (layout.shapes, layout.alignment)
            for name, p in self.named_parameters(recurse=False)
            if (layout := parameter_layout(p)) is not None
        }

    def _restore_layouts(self, layouts):
        for name, (shapes, alignment) in layouts.items():
            p = getattr(self, name)
            if parameter_layout(p) is None:
                p._compact_layout = MatrixLayout(shapes, p.device, alignment=alignment)

    def __getstate__(self):
        state = super().__getstate__()
        state['_copied_compact_layouts'] = self._compact_layouts()
        return state

    def __setstate__(self, state):
        layouts = state.pop('_copied_compact_layouts', {})
        super().__setstate__(state)
        self._restore_layouts(layouts)

    def _apply(self, fn, recurse=True):
        layouts = self._compact_layouts()
        result = super()._apply(fn, recurse=recurse)
        self._restore_layouts(layouts)
        return result


def _select_tensor_pack(p, indices):
    layout = parameter_layout(p)
    if layout is None:
        return nn._make_tensor_pack_like(p, data=p.data[indices])
    indices = indices.tolist()
    if any(not -layout.count <= i < layout.count for i in indices):
        raise IndexError('Compact pack index out of range')
    indices = [i % layout.count for i in indices]
    selected = MatrixLayout(
        tuple(layout.shapes[i] for i in indices), p.device, alignment=layout.alignment
    )
    return _new_parameter(layout.gather(p.detach(), indices), selected, p.requires_grad)


def _pack_tensors(module):
    for name, x in itertools.chain(module.named_parameters(), module.named_buffers()):
        if isinstance(x, nn.ParameterPack | nn.BufferPack):
            submodule_name, _, attr = name.rpartition('.')
            submodule = (
                module.get_submodule(submodule_name) if submodule_name else module
            )
            yield submodule, attr, x


def _remove(self, *, pack_idx):
    if not any(parameter_layout(p) is not None for p in self.parameters()):
        return _stock_remove(self, pack_idx=pack_idx)
    nn._check_module_pack(self)
    nn.check_pack_idx(pack_idx, self.pack_size)
    if len(pack_idx) != len(torch.unique(pack_idx)):
        raise ValueError('Pack indices to remove must be unique')

    keep_pack_idx = None
    old_to_new_parameters = {}
    for submodule, attr, x in _pack_tensors(self):
        if keep_pack_idx is None:
            keep_pack_idx = nn.make_complementary_pack_idx(
                pack_idx, pack_size=pack_size(x)
            )
        new_x = _select_tensor_pack(x, keep_pack_idx)
        if isinstance(x, nn.BufferPack):
            submodule.register_buffer(
                attr,
                new_x,
                persistent=attr not in submodule._non_persistent_buffers_set,
            )
        else:
            setattr(submodule, attr, new_x)
            assert isinstance(new_x, nn.ParameterPack)
            old_to_new_parameters[x] = new_x

    for submodule in self.modules():
        if isinstance(submodule, nn.PackView):
            submodule._pack_size -= len(pack_idx)

    return old_to_new_parameters


@contextlib.contextmanager
def _temporarily_select(self, *, pack_idx):
    if not any(parameter_layout(p) is not None for p in self.parameters()):
        with _stock_select(self, pack_idx=pack_idx):
            yield
        return
    nn._check_module_pack(self)
    nn.check_pack_idx(pack_idx, None)

    for submodule in self.modules():
        if submodule.training:
            raise RuntimeError(
                'The module and all its submodules must be in evaluation mode to'
                ' use this method'
            )

    original_modules_and_tensors = []
    original_pack_views = []

    try:
        for submodule, attr, x in _pack_tensors(self):
            setattr(submodule, attr, _select_tensor_pack(x, pack_idx))
            original_modules_and_tensors.append((submodule, attr, x))

        for submodule in self.modules():
            if isinstance(submodule, nn.PackView):
                original_pack_views.append((submodule, submodule.pack_size))
                submodule._pack_size = len(pack_idx)

        yield

    finally:
        for submodule, attr, parameter in original_modules_and_tensors:
            setattr(submodule, attr, parameter)
        for submodule, pack_size in original_pack_views:
            submodule._pack_size = pack_size


def _optimizer_pack_remove(
    optimizer: torch.optim.Optimizer,
    *,
    pack_idx: torch.Tensor,
    old_to_new_parameters: dict[nn.ParameterPack, nn.ParameterPack],
) -> None:
    if not any(parameter_layout(p) is not None for p in old_to_new_parameters):
        return _stock_optimizer_remove(
            optimizer, pack_idx=pack_idx, old_to_new_parameters=old_to_new_parameters
        )
    if not old_to_new_parameters:
        raise ValueError(
            'The mapping from old parameters to new parameters must not be empty'
        )

    pack_size = _optimizer_pack_size(optimizer)
    if pack_size is None:
        raise ValueError('Failed to infer the pack size')

    nn.check_pack_idx(pack_idx, pack_size)

    keep_pack_idx = nn.make_complementary_pack_idx(pack_idx, pack_size=pack_size)

    for group in optimizer.param_groups:
        for key, value in list(group.items()):
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                group[key] = value[keep_pack_idx]
            del key, value

        for i, p in list(enumerate(group['params'])):
            if isinstance(p, nn.ParameterPack):
                state = optimizer.state.pop(p, None)
                if state is not None:
                    if parameter_layout(p) is not None:
                        indices = keep_pack_idx.tolist()
                        layout = parameter_layout(p)
                        state['matrix_shapes'] = tuple(
                            layout.shapes[i] for i in indices
                        )
                        for key, value in list(state.items()):
                            if isinstance(value, torch.Tensor) and value.ndim > 0:
                                state[key] = (
                                    value[keep_pack_idx]
                                    if key == 'step'
                                    else layout.gather(value, indices)
                                )
                    else:
                        for key, value in list(state.items()):
                            if isinstance(value, torch.Tensor) and value.ndim > 0:
                                state[key] = value[keep_pack_idx]
                            del key, value
                p_new = old_to_new_parameters[p]
                group['params'][i] = p_new
                if state is not None:
                    optimizer.state[p_new] = state

    if isinstance(optimizer, optim.MuonAdamWPack):
        optimizer._grouped_runtimes.clear()


def _optimizer_pack_reset_state(
    optimizer: torch.optim.Optimizer, *, pack_idx: torch.Tensor
) -> None:
    if not any(
        parameter_layout(p) is not None
        for group in optimizer.param_groups
        for p in group['params']
    ):
        return _stock_reset_state(optimizer, pack_idx=pack_idx)
    nn.check_pack_idx(pack_idx, _optimizer_pack_size(optimizer))

    for group in optimizer.param_groups:
        for p in group['params']:
            if isinstance(p, nn.ParameterPack):
                state = optimizer.state.get(p)
                if state is not None:
                    if parameter_layout(p) is not None:
                        layout = parameter_layout(p)
                        old_shapes = state['matrix_shapes']
                        old_layout = MatrixLayout(
                            old_shapes, p.device, alignment=layout.alignment
                        )
                        count = len(old_shapes)
                        reset = {i % count for i in pack_idx.tolist()}
                        for key, value in list(state.items()):
                            if isinstance(value, torch.Tensor) and value.ndim > 0:
                                if key == 'step':
                                    value[pack_idx] = 0
                                elif old_shapes == layout.shapes:
                                    for i in reset:
                                        layout.matrix(value, i).zero_()
                                else:
                                    state[key] = new_value = torch.zeros_like(p)
                                    for i in range(count):
                                        if i not in reset:
                                            layout.matrix(new_value, i).copy_(
                                                old_layout.matrix(value, i)
                                            )
                        state['matrix_shapes'] = layout.shapes
                    else:
                        for value in state.values():
                            if isinstance(value, torch.Tensor) and value.ndim > 0:
                                value[pack_idx] = 0


_stock_remove = nn.ModulePack.remove
_stock_select = nn.ModulePack.temporarily_select
_stock_add_group = optim.OptimizerPack.add_param_group
_stock_optimizer_remove = optim.optimizer_pack_remove
_stock_reset_state = optim.optimizer_pack_reset_state


def _optimizer_pack_size(optimizer):
    for group in optimizer.param_groups:
        for p in group['params']:
            if isinstance(p, nn.ParameterPack):
                return pack_size(p)
    return None


def _add_param_group(self, param_group):
    params = param_group['params']
    if isinstance(params, torch.Tensor):
        params = [params]
    elif not isinstance(params, set):
        params = list(params)
    param_group['params'] = params
    if (
        not isinstance(params, list)
        or not params
        or parameter_layout(params[0]) is None
    ):
        return _stock_add_group(self, param_group)
    result = torch.optim.Optimizer.add_param_group(self, param_group)
    group = self.param_groups[-1]
    for p in group['params']:
        if not isinstance(p, nn.ParameterPack):
            raise TypeError('For now, only parameter packs are supported')
    for key, value in list(group.items()):
        if key != 'params':
            group[key] = optim._make_group_value(
                value, pack_size(params[0]), params[0].device
            )
    return result


def install_pack_support():
    nn.ModulePack.remove = _remove
    nn.ModulePack.temporarily_select = _temporarily_select
    optim.OptimizerPack.add_param_group = _add_param_group
    optim._get_pack_size = _optimizer_pack_size
    optim.optimizer_pack_remove = _optimizer_pack_remove
    optim.optimizer_pack_reset_state = _optimizer_pack_reset_state
