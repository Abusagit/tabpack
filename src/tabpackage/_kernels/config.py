"""Validate per-run CUDA choices before loading optional backends."""

from dataclasses import dataclass

LINEAR = ('native', 'triton', 'coo_row', 'coo_z', 'coo_hilbert')
PADDED = {
    'linear',
    'muon',
    'newton_schulz',
    'gram_cuda_graph',
    'ns_cuda_graph',
    'cublas_bx',
}
EPILOGUES = ('separate', 'relu', 'relu_dropout')


@dataclass(frozen=True)
class KernelConfig:
    layout: str = 'padded'
    compile_gather: bool = False
    dynamic_pack: bool = False
    first_linear: str = 'native'
    hidden_linear: str = 'native'
    output_linear: str = 'native'
    muon: str = 'padded'
    newton_schulz: str = 'standard'
    ns_cuda_graph: bool = False
    gram_cuda_graph: bool = False
    cublas_bx: str = 'auto'
    rectangular_epilogue: str = 'separate'
    square_epilogue: str = 'separate'
    newton_schulz_algorithm: str = 'standard'
    gram_split_k: int = 1
    first_optimizer_tile: int = 64
    backbone_tile: int = 64
    backbone_warps: int = 4
    backbone_autotune: bool = False
    direct_input: bool = False

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            raise TypeError('kernels must be a mapping')
        opts = raw.copy()
        layout = opts.pop('layout', 'padded')
        compile_gather = opts.pop('compile_gather', False)
        if type(compile_gather) is not bool:
            raise TypeError('compile_gather must be boolean')
        dynamic_pack = opts.pop('dynamic_pack', False)
        if type(dynamic_pack) is not bool:
            raise TypeError('dynamic_pack must be boolean')
        active = {}
        if layout == 'padded':
            options = opts
            opts = {}
            linear = options.pop('linear', 'native')
            for role in ('first_linear', 'hidden_linear', 'output_linear'):
                active[role] = options.pop(role, linear)
        elif layout in ('active_hidden', 'active_grouped_first'):
            options = {}
            active['backbone_autotune'] = opts.pop('backbone_autotune', False)
            active['backbone_warps'] = opts.pop('backbone_warps', 4)
            active['backbone_tile'] = opts.pop('backbone_tile', 64)
            active['square_epilogue'] = opts.pop('square_epilogue', 'separate')
            if layout == 'active_hidden':
                first = opts.pop('first', {})
                if not isinstance(first, dict):
                    raise TypeError('kernels.first must be a mapping')
                options = first.copy()
                active['first_linear'] = options.pop('linear', 'native')
            else:
                for key in (
                    'rectangular_epilogue',
                    'newton_schulz_algorithm',
                    'gram_split_k',
                    'first_optimizer_tile',
                    'direct_input',
                ):
                    if key in opts:
                        active[key] = opts.pop(key)
        else:
            raise ValueError(f'Unknown kernel layout {layout!r}')
        unknown = set(opts) | (set(options) - PADDED)
        if unknown:
            raise ValueError(f'Unexpected options for {layout}: {sorted(unknown)}')
        obj = cls(
            layout=layout,
            compile_gather=compile_gather,
            dynamic_pack=dynamic_pack,
            **active,
            **options,
        )
        if any(
            l not in LINEAR
            for l in (obj.first_linear, obj.hidden_linear, obj.output_linear)
        ):
            raise ValueError('Unknown linear implementation')
        if obj.muon not in ('padded', 'triton', 'torch', 'cublas'):
            raise ValueError('Unknown Muon backend')
        if obj.newton_schulz not in ('standard', 'auto_gram'):
            raise ValueError('Unknown Newton-Schulz algorithm')
        if obj.muon == 'torch' and obj.newton_schulz != 'auto_gram':
            raise ValueError('Torch Gram reference requires auto_gram')
        if obj.muon in ('padded', 'cublas') and obj.newton_schulz != 'standard':
            raise ValueError('auto_gram requires Triton or Torch')
        if obj.cublas_bx not in ('auto', 'grouped', 'lt') or (
            'cublas_bx' in options and obj.muon != 'cublas'
        ):
            raise ValueError('Invalid cuBLAS BX selection')
        for flag in (obj.ns_cuda_graph, obj.gram_cuda_graph):
            if type(flag) is not bool:
                raise TypeError('Graph flags must be booleans')
            if flag and obj.muon != 'triton':
                raise ValueError('Replay requires Triton Muon')
        if obj.gram_cuda_graph and (
            obj.ns_cuda_graph or obj.newton_schulz != 'auto_gram'
        ):
            raise ValueError(
                'Gram-only replay requires auto_gram and excludes ns_cuda_graph'
            )
        if (
            obj.square_epilogue not in EPILOGUES
            or obj.rectangular_epilogue not in EPILOGUES
        ):
            raise ValueError('Unknown active epilogue')
        if obj.newton_schulz_algorithm not in ('standard', 'gram'):
            raise ValueError('Invalid active first-layer algorithm')
        if type(obj.gram_split_k) is not int or obj.gram_split_k not in (1, 2, 4):
            raise ValueError('Invalid Gram split-K')
        if type(
            obj.first_optimizer_tile
        ) is not int or obj.first_optimizer_tile not in (32, 64):
            raise ValueError('Invalid first optimizer tile')
        if type(obj.backbone_tile) is not int or obj.backbone_tile not in (32, 64, 128):
            raise ValueError('Invalid backbone tile')
        if type(obj.backbone_warps) is not int or obj.backbone_warps not in (4, 8):
            raise ValueError('Invalid backbone warp count')
        if type(obj.backbone_autotune) is not bool:
            raise TypeError('backbone_autotune must be boolean')
        if type(obj.direct_input) is not bool:
            raise TypeError('direct_input must be boolean')
        return obj

    def validate(self, cfg):
        from tabpackage import optim

        if self.dynamic_pack and not cfg.compile_model:
            raise ValueError('dynamic_pack requires compile_model')
        if cfg.optimizer.get('type') is not optim.MuonAdamWPack:
            raise ValueError(
                'Kernel selection expects the native MuonAdamWPack factory'
            )
        if cfg.optimizer.get('muon_backend') == 'grouped' and self.muon != 'cublas':
            raise ValueError('Conflicting Muon backend settings')
        if cfg.compile_optimizer_muon_newton_schulz and self.muon not in (
            'padded',
            'torch',
        ):
            raise ValueError('Only PyTorch Muon can use compiled Newton-Schulz')
        if cfg.compile_model_numerical_embeddings and not cfg.model.get(
            'numerical_embeddings'
        ):
            raise ValueError('Cannot compile missing embeddings')
        if self != KernelConfig() and cfg.device.type != 'cuda':
            raise ValueError('Accelerated kernels require CUDA')
        if self.layout == 'padded':
            return
        if self.direct_input and cfg.model.get('numerical_embeddings'):
            raise ValueError('Direct input requires unembedded features')
        import torch

        if cfg.autocast_dtype != torch.bfloat16:
            raise ValueError('Active layouts require BF16')
        if self.layout == 'active_grouped_first' and (
            cfg.compile_model_first_block or cfg.compile_optimizer_muon_newton_schulz
        ):
            raise ValueError(
                'Active first block bypasses first-block and Muon compilation'
            )
        if cfg.max_pack_size != cfg.n_models or not cfg.per_model_hyperparameters:
            raise ValueError('Active layouts require an explicit full initial pack')
        if (
            cfg.optimizer.get('muon_skip_zero_updates')
            or cfg.model.get('forward_impl') == 'dense'
        ):
            raise ValueError('Active layouts use their own routing and skip policy')
        if set(cfg.optimizer) - {'type', 'muon_backend', 'muon_skip_zero_updates'}:
            raise ValueError(
                'Unsupported native optimizer overrides with the active layout'
            )
        for hp in cfg.per_model_hyperparameters:
            if set(hp.get('optimizer', {})) != {
                'adamw_lr',
                'muon_lr',
                'weight_decay',
            } or not {'d_block', 'n_blocks', 'dropout'} <= set(hp.get('model', {})):
                raise ValueError(
                    'Active layouts require explicit widths, depths, dropout, '
                    'learning rates and weight decay'
                )

    def linear_types(self):
        from tabpackage.nn import LinearPack

        types = {'native': LinearPack}
        names = (self.first_linear, self.hidden_linear, self.output_linear)
        if any(name != 'native' for name in names):
            from .padded.triton_linear_coo import (
                TritonCOOLinearPack,
                TritonCOOLinearPackHilbert,
                TritonCOOLinearPackZ,
                TritonGroupedLinearPack,
            )

            types.update(
                triton=TritonGroupedLinearPack,
                coo_row=TritonCOOLinearPack,
                coo_z=TritonCOOLinearPackZ,
                coo_hilbert=TritonCOOLinearPackHilbert,
            )
        return tuple(types[name] for name in names)

    def configure_optimizer(self, kwargs):
        if self.muon == 'triton':
            from .padded.triton_muon import TritonMuonAdamWPack

            kwargs.update(
                type=TritonMuonAdamWPack,
                newton_schulz_algorithm='gram'
                if self.newton_schulz == 'auto_gram'
                else 'standard',
                ns_cuda_graph=self.ns_cuda_graph,
                gram_cuda_graph=self.gram_cuda_graph,
            )
        elif self.muon == 'torch':
            from .padded.torch_gram_muon import TorchGramMuonAdamWPack

            kwargs.update(type=TorchGramMuonAdamWPack)
        elif self.muon == 'cublas':
            kwargs.update(muon_backend='grouped', cublas_bx=self.cublas_bx)

    def attach(self, model, optimizer, cfg):
        from .active.tabpack_adapter import ActiveTabPackBackend

        return ActiveTabPackBackend(
            model,
            optimizer,
            list(range(cfg.n_models)),
            cfg.per_model_hyperparameters,
            grouped_first=self.layout == 'active_grouped_first',
            rectangular_epilogue=self.rectangular_epilogue,
            square_epilogue=self.square_epilogue,
            first_optimizer_tile=self.first_optimizer_tile,
            backbone_tile=self.backbone_tile,
            backbone_warps=self.backbone_warps,
            backbone_autotune=self.backbone_autotune,
            autotune_batch_size=cfg.batch_size,
            direct_input=self.direct_input,
            gram_split_k=self.gram_split_k,
            newton_schulz_algorithm=self.newton_schulz_algorithm,
        )
