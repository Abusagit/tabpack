"""Experimental compact numerical-channel computation with padded parameter storage.

Only install() changes behavior. Parameters, optimizer state and update scaling retain
original shapes. Compact first-linear autograd and NS include gather/scatter cost.
"""

import dataclasses

import torch

from tabpackage import nn, optim
from tabpackage._muon_grouped import GroupedNewtonSchulz

_SPECS = {}
_INSTALLED = False
_ORIGINAL_TAB_FORWARD = nn.TabPack.forward
_ORIGINAL_LINEAR_FORWARD = nn.LinearPack.forward
_ORIGINAL_STEP_MUON = optim.MuonAdamWPack._step_muon
_ORIGINAL_VALIDATE = optim.MuonAdamWPack._validate_grouped_updates


@dataclasses.dataclass
class Group:
    dimension: int
    members: list[int]
    indices: torch.Tensor
    columns: torch.Tensor


@dataclasses.dataclass
class Spec:
    groups: list[Group]
    pack_size: int
    features: int
    max_dimension: int
    full_columns: int


def _spec(model):
    embedding = model.num_module
    first = model.backbone.blocks[0].linear
    dims = embedding.d_embedding
    version = None if dims is None or dims.is_inference() else dims._version
    key = (id(dims), version, embedding.pack_size, first.weight.device)
    cached = getattr(embedding, '_h4_spec', None)
    if cached is None or cached[0] != key:
        sizes = (
            [embedding.max_d_embedding] * embedding.pack_size
            if dims is None
            else dims.tolist()
        )
        groups = []
        numerical_columns = model._n_numerical_features * embedding.max_d_embedding
        for dimension in sorted(set(sizes)):
            members = [i for i, size in enumerate(sizes) if size == dimension]
            columns = torch.cat(
                [
                    (
                        torch.arange(
                            model._n_numerical_features, device=first.weight.device
                        )[:, None]
                        * embedding.max_d_embedding
                        + torch.arange(dimension, device=first.weight.device)
                    ).flatten(),
                    torch.arange(
                        numerical_columns,
                        first.max_in_features,
                        device=first.weight.device,
                    ),
                ]
            )
            groups.append(
                Group(
                    dimension,
                    members,
                    torch.tensor(members, device=first.weight.device),
                    columns,
                )
            )
        cached = (
            key,
            Spec(
                groups,
                embedding.pack_size,
                model._n_numerical_features,
                embedding.max_d_embedding,
                first.max_in_features,
            ),
        )
        embedding._h4_spec = cached
    _SPECS[id(first.weight)] = cached[1]
    return cached[1]


def _weight_columns(weight, group):
    rows = torch.arange(weight.shape[1], device=weight.device)
    return weight[
        group.indices[:, None, None], rows[None, :, None], group.columns[None, None, :]
    ]


class CompactLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, bias, spec, *inputs):
        dtype = (
            torch.get_autocast_dtype(weight.device.type)
            if torch.is_autocast_enabled(weight.device.type)
            else weight.dtype
        )
        saved = []
        output = None
        for group, x in zip(spec.groups, inputs, strict=True):
            compact_weight = _weight_columns(weight, group).to(dtype)
            compact_input = x.to(dtype)
            if bias is None:
                value = torch.bmm(compact_input, compact_weight.mT)
            else:
                compact_bias = bias.index_select(0, group.indices).to(dtype)
                value = torch.baddbmm(
                    compact_bias[:, None], compact_input, compact_weight.mT
                )
            if output is None:
                output = value.new_empty(
                    (spec.pack_size, value.shape[1], weight.shape[1])
                )
            output.index_copy_(0, group.indices, value)
            saved.extend((compact_input, compact_weight))
        ctx.save_for_backward(*saved)
        ctx.spec = spec
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.input_dtypes = [x.dtype for x in inputs]
        ctx.has_bias = bias is not None
        return output

    @staticmethod
    def backward(ctx, grad_output):
        spec = ctx.spec
        grad_weight = torch.zeros(
            ctx.weight_shape, device=grad_output.device, dtype=ctx.weight_dtype
        )
        grad_bias = (
            torch.empty(
                ctx.weight_shape[:2], device=grad_output.device, dtype=ctx.weight_dtype
            )
            if ctx.has_bias
            else None
        )
        input_gradients = []
        for k, group in enumerate(spec.groups):
            x, weight = ctx.saved_tensors[2 * k : 2 * k + 2]
            grad = grad_output.index_select(0, group.indices).to(x.dtype)
            grad_input = torch.bmm(grad, weight).to(ctx.input_dtypes[k])
            grad_compact_weight = torch.bmm(grad.mT, x).to(ctx.weight_dtype)
            for j, member in enumerate(group.members):
                grad_weight[member].index_copy_(
                    1, group.columns, grad_compact_weight[j]
                )
            if grad_bias is not None:
                grad_bias.index_copy_(
                    0, group.indices, grad.sum(1).to(ctx.weight_dtype)
                )
            input_gradients.append(grad_input)
        return grad_weight, grad_bias, None, *input_gradients


@dataclasses.dataclass
class CompactInput:
    spec: Spec
    inputs: list[torch.Tensor]


def _linear_forward(self, x, pack_idx=None):
    if not isinstance(x, CompactInput):
        return _ORIGINAL_LINEAR_FORWARD(self, x, pack_idx)
    assert pack_idx is None
    result = CompactLinear.apply(self.weight, self.bias, x.spec, *x.inputs)
    if self.out_features is not None:
        mask = (
            torch.arange(self.max_out_features, device=result.device)[None]
            < self.out_features[:, None]
        )
        result = result * mask.to(result.dtype)[:, None]
    return result


def _tab_forward(self, x_num, x_cat, pack_idx=None):
    if (
        pack_idx is not None
        or not isinstance(self.num_module, nn.CosineEmbeddingsPack)
        or x_num is None
    ):
        return _ORIGINAL_TAB_FORWARD(self, x_num, x_cat, pack_idx)
    embedding = self.num_module
    spec = _spec(self)
    numeric = self.pack_view(x_num)
    categorical = (
        None if x_cat is None else self.pack_view(self.cat_module(x_cat).float())
    )
    inputs = []
    for group in spec.groups:
        indices = group.indices
        dimension = group.dimension
        original = numeric.index_select(0, indices)
        weight = embedding.weight.index_select(0, indices)[..., : dimension - 1]
        bias = embedding.bias.index_select(0, indices)[..., : dimension - 1]
        value = torch.cos(
            torch.addcmul(
                (bias * (2 * torch.pi))[:, None],
                (weight * (2 * torch.pi))[:, None],
                original[..., None],
            )
        )
        value = torch.cat((original[..., None], value), dim=-1)
        affine_weight = embedding.elementwise_affine_weight.index_select(0, indices)[
            ..., :dimension
        ]
        affine_bias = embedding.elementwise_affine_bias.index_select(0, indices)[
            ..., :dimension
        ]
        value = torch.addcmul(
            affine_bias[:, None], affine_weight[:, None], value
        ).flatten(-2)
        if categorical is not None:
            value = torch.cat((value, categorical.index_select(0, indices)), dim=-1)
        inputs.append(value)
    hidden = self.backbone(CompactInput(spec, inputs))
    return self.output(hidden)


class CompactNS(GroupedNewtonSchulz):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.compact_runtimes = {}
        self.widths_key = None
        self.compact_widths = {}

    def validate_padding(self, update, widths, *, rectangular=False):
        # Dropping columns is valid only when their *update*, including momentum,
        # is zero. Extend the existing all-group transactional preflight scan.
        key = (id(widths), widths._version, tuple(update.shape), update.device)
        if key != self.mask_key:
            omitted = torch.ones(
                self.spec.pack_size,
                self.spec.full_columns,
                device=update.device,
                dtype=torch.bool,
            )
            for group in self.spec.groups:
                for member in group.members:
                    omitted[member, group.columns] = False
            rows = torch.arange(update.shape[1], device=update.device)
            self.padding_mask = (
                rows[None, :, None] >= widths[:, None, None]
            ) | omitted[:, None, :]
            self.mask_key = key
        if torch.any((update != 0) & self.padding_mask).item():
            raise ValueError(
                'grouped Muon requires zero update padding; compact numerical '
                'columns cannot discard nonzero update or momentum'
            )

    def __call__(self, update, widths, steps=5, active_pack_idx=None, **kwargs):
        if active_pack_idx is not None:
            # Canonical protocol has skip-zero=false. Preserve the general path.
            return super().__call__(update, widths, steps, active_pack_idx, **kwargs)
        widths_key = (id(widths), widths._version)
        if self.widths_key != widths_key:
            self.compact_widths = {
                k: widths.index_select(0, group.indices)
                for k, group in enumerate(self.spec.groups)
            }
            self.widths_key = widths_key
        result = torch.zeros_like(update, dtype=torch.bfloat16)
        for k, group in enumerate(self.spec.groups):
            compact_update = _weight_columns(update, group)
            compact_widths = self.compact_widths[k]
            if compact_update.shape[1] > compact_update.shape[2]:
                compact_result = optim._zeropower_via_newtonschulz5(
                    compact_update, steps
                )
            else:
                runtime = self.compact_runtimes.setdefault(k, GroupedNewtonSchulz())
                compact_result = runtime(
                    compact_update,
                    compact_widths,
                    steps,
                    rectangular=True,
                    _padding_checked=True,
                )
            for j, member in enumerate(group.members):
                result[member].index_copy_(1, group.columns, compact_result[j])
        return result


def _prime_compact_runtimes(self):
    for group in self.param_groups:
        for parameter in group['params']:
            spec = _SPECS.get(id(parameter))
            if spec is not None and group.get('muon_grouped_widths') is not None:
                current = self._grouped_runtimes.get(id(parameter))
                if not isinstance(current, CompactNS) or current.spec is not spec:
                    self._grouped_runtimes[id(parameter)] = CompactNS(spec)


def _validate_grouped_updates(self):
    _prime_compact_runtimes(self)
    return _ORIGINAL_VALIDATE(self)


def _step_muon(self, group):
    return _ORIGINAL_STEP_MUON(self, group)


def install():
    global _INSTALLED
    if not _INSTALLED:
        nn.TabPack.forward = _tab_forward
        nn.LinearPack.forward = _linear_forward
        optim.MuonAdamWPack._step_muon = _step_muon
        optim.MuonAdamWPack._validate_grouped_updates = _validate_grouped_updates
        _INSTALLED = True
