"""Finite H3 tuning candidates for the actual Homecredit first operation.

Old measured modules are imported, never edited. FP32 cosine/affine and BF16 input
rounding are preserved. Candidate differences are layouts and launch parameters;
implicit_compact additionally skips masked numerical columns inside the fused GEMM.

The raw API is forward(inputs, candidate, audit=False) / backward(inputs, dy,
candidate, audit=False). inputs is the 10-tensor FusedFirst argument sequence.
With audit=True, return (result, compilation_metadata_and_asm). first(*inputs,
candidate=...) exposes the same operation as a custom autograd Function.
"""

import os
import re

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import h3_fused as old
from . import h3_full as old_full

CANDIDATES = {
    'control': dict(fwd=(64,512,32,8,2), dw=(128,64,32,4,2), dx=(32,64,4,2), layout='flat'),
    'dw512k32': dict(fwd=(64,512,32,8,2), dw=(512,32,32,8,2), dx=(32,64,4,2), layout='flat'),
    'dw512k64': dict(fwd=(64,512,32,8,2), dw=(512,64,32,8,2), dx=(32,64,4,2), layout='flat'),
    'bm32_dw512': dict(fwd=(32,512,32,8,2), dw=(512,64,32,8,2), dx=(32,64,4,2), layout='flat'),
    'bm128_bn256': dict(fwd=(128,256,32,8,2), dw=(512,64,32,8,2), dx=(32,64,4,2), layout='flat'),
    'features64': dict(fwd=(64,256,64,8,2), dw=(512,64,32,8,2), dx=(32,64,4,2), layout='feature', dx_features=2),
    'features64_s1': dict(fwd=(64,512,64,8,1), dw=(512,64,32,8,1), dx=(32,128,4,1), layout='feature', dx_features=4),
    'features32': dict(fwd=(32,512,64,8,1), dw=(512,64,64,8,1), dx=(64,128,8,1), layout='feature', dx_features=4),
    'moderate256': dict(fwd=(32,256,32,4,1), dw=(512,64,32,8,2), dx=(32,64,4,2), layout='flat'),
    'fast_trig': dict(fwd=(64,512,64,8,1), dw=(512,64,32,8,1), dx=(32,128,4,1), layout='feature', dx_features=4, fast_trig=True, approximate=True),
    'implicit_compact': dict(fwd=(64,512,32,8,2), dw=(512,64,32,8,2), dx=(32,128,4,2), layout='compact'),
    'best_mix': {'fwd': (64, 256, 64, 8, 2), 'dw': (512, 64, 64, 8, 1), 'dx': (64, 128, 8, 1), 'layout': 'feature', 'dx_features': 4},
}
DEFAULT_CANDIDATE = 'dw512k64'
_REFERENCE_FIRST = old.FusedFirst


@triton.jit
def _cos(value, FAST:tl.constexpr):
    if FAST:
        return libdevice.fast_cosf(value)
    return libdevice.cos(value)


@triton.jit
def _sin(value, FAST:tl.constexpr):
    if FAST:
        return libdevice.fast_sinf(value)
    return libdevice.sin(value)


@triton.jit
def _fwd_features(X,C,EW,EB,AW,AB,W,BIAS,EDIM,WIDTH,Y,
                  M:tl.constexpr,N:tl.constexpr,F:tl.constexpr,E:tl.constexpr,
                  K:tl.constexpr,NC:tl.constexpr,
                  XPS:tl.constexpr,XMS:tl.constexpr,XFS:tl.constexpr,
                  CPS:tl.constexpr,CMS:tl.constexpr,CCS:tl.constexpr,
                  BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,FAST:tl.constexpr=False):
    p=tl.program_id(2)
    rm=tl.program_id(0)*BM+tl.arange(0,BM)
    rn=tl.program_id(1)*BN+tl.arange(0,BN)
    rf=tl.arange(0,BK//E)
    re=tl.arange(0,E)
    dim,width=tl.load(EDIM+p),tl.load(WIDTH+p)
    acc=tl.zeros((BM,BN),tl.float32)
    for group in range(tl.cdiv(F,BK//E)):
        f=group*(BK//E)+rf
        # Load x once per object/feature, then broadcast along embedding channels.
        x=tl.load(X+p*XPS+rm[:,None]*XMS+f[None,:]*XFS,
                  (rm[:,None]<M)&(f[None,:]<F),other=0)
        ew=tl.load(EW+p*F*(E-1)+f[:,None]*(E-1)+re[None,:]-1,
                   (f[:,None]<F)&(re[None,:]>0),other=0)*6.283185307179586
        eb=tl.load(EB+p*F*(E-1)+f[:,None]*(E-1)+re[None,:]-1,
                   (f[:,None]<F)&(re[None,:]>0),other=0)*6.283185307179586
        k=f[:,None]*E+re[None,:]
        aw=tl.load(AW+p*F*E+k,f[:,None]<F,other=0)
        ab=tl.load(AB+p*F*E+k,f[:,None]<F,other=0)
        arg=tl.fma(x[:,:,None],ew[None,:,:],eb[None,:,:])
        emb=tl.where(re[None,None,:]==0,x[:,:,None],_cos(arg,FAST))
        value=tl.fma(aw[None,:,:],emb,ab[None,:,:])
        value=tl.where((re[None,None,:]<dim)&(f[None,:,None]<F)&(rm[:,None,None]<M),value,0.)
        value=tl.reshape(value,(BM,BK)).to(tl.bfloat16)
        flatk=group*BK+tl.arange(0,BK)
        # W's physical rows are contiguous in K: load [N,K], then transpose for MMA.
        w=tl.load(W+p*N*K+rn[:,None]*K+flatk[None,:],
                  (rn[:,None]<N)&(flatk[None,:]<F*E),other=0).to(tl.bfloat16)
        acc=tl.dot(value,tl.trans(w),acc)
    for group in range(tl.cdiv(NC,BK)):
        c=group*BK+tl.arange(0,BK)
        value=tl.load(C+p*CPS+rm[:,None]*CMS+c[None,:]*CCS,
                      (rm[:,None]<M)&(c[None,:]<NC),other=0).to(tl.bfloat16)
        w=tl.load(W+p*N*K+rn[:,None]*K+(F*E+c[None,:]),
                  (rn[:,None]<N)&(c[None,:]<NC),other=0).to(tl.bfloat16)
        acc=tl.dot(value,tl.trans(w),acc)
    bias=tl.load(BIAS+p*N+rn,rn<N,other=0).to(tl.bfloat16).to(tl.float32)
    y=(acc+bias[None,:]).to(tl.bfloat16)
    y=tl.where(rn[None,:]<width,y,0.)
    tl.store(Y+p*M*N+rm[:,None]*N+rn[None,:],y,(rm[:,None]<M)&(rn[None,:]<N))


@triton.jit
def _fwd_compact(X,C,EW,EB,AW,AB,W,BIAS,EDIM,WIDTH,Y,
                 M:tl.constexpr,N:tl.constexpr,F:tl.constexpr,E:tl.constexpr,
                 K:tl.constexpr,NC:tl.constexpr,
                 XPS:tl.constexpr,XMS:tl.constexpr,XFS:tl.constexpr,
                 CPS:tl.constexpr,CMS:tl.constexpr,CCS:tl.constexpr,
                 BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,FAST:tl.constexpr=False):
    p=tl.program_id(2)
    rm=tl.program_id(0)*BM+tl.arange(0,BM)
    rn=tl.program_id(1)*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    dim,width=tl.load(EDIM+p),tl.load(WIDTH+p)
    # The canonical workload uses exactly these power-of-two dimensions.
    shift=tl.where(dim==4,2,tl.where(dim==8,3,tl.where(dim==16,4,5)))
    numk=F*dim
    effective_k=numk+NC
    acc=tl.zeros((BM,BN),tl.float32)
    for group in range(tl.cdiv(effective_k,BK)):
        ck=group*BK+rk
        is_num=ck<numk
        f=ck>>shift
        channel=ck&(dim-1)
        original_k=tl.where(is_num,f*E+channel,F*E+ck-numk)
        x=tl.load(X+p*XPS+rm[:,None]*XMS+f[None,:]*XFS,
                  (rm[:,None]<M)&is_num[None,:],other=0)
        ew=tl.load(EW+p*F*(E-1)+f*(E-1)+channel-1,is_num&(channel>0),other=0)*6.283185307179586
        eb=tl.load(EB+p*F*(E-1)+f*(E-1)+channel-1,is_num&(channel>0),other=0)*6.283185307179586
        aw=tl.load(AW+p*F*E+original_k,is_num,other=0)
        ab=tl.load(AB+p*F*E+original_k,is_num,other=0)
        arg=tl.fma(x,ew[None,:],eb[None,:])
        emb=tl.where(channel[None,:]==0,x,_cos(arg,FAST))
        value=tl.fma(aw[None,:],emb,ab[None,:])
        if NC>0:
            cat=tl.load(C+p*CPS+rm[:,None]*CMS+(ck[None,:]-numk)*CCS,
                        (rm[:,None]<M)&~is_num[None,:]&(ck[None,:]<effective_k),other=0)
            value=tl.where(is_num[None,:],value,cat)
        value=tl.where((rm[:,None]<M)&(ck[None,:]<effective_k),value,0.).to(tl.bfloat16)
        w=tl.load(W+p*N*K+rn[:,None]*K+original_k[None,:],
                  (rn[:,None]<N)&(ck[None,:]<effective_k),other=0).to(tl.bfloat16)
        acc=tl.dot(value,tl.trans(w),acc)
    bias=tl.load(BIAS+p*N+rn,rn<N,other=0).to(tl.bfloat16).to(tl.float32)
    y=(acc+bias[None,:]).to(tl.bfloat16)
    y=tl.where(rn[None,:]<width,y,0.)
    tl.store(Y+p*M*N+rm[:,None]*N+rn[None,:],y,(rm[:,None]<M)&(rn[None,:]<N))


@triton.jit
def _dw_features(X,C,EW,EB,AW,AB,DY,EDIM,WIDTH,DW,
                 M:tl.constexpr,N:tl.constexpr,F:tl.constexpr,E:tl.constexpr,
                 K:tl.constexpr,NC:tl.constexpr,
                 XPS:tl.constexpr,XMS:tl.constexpr,XFS:tl.constexpr,
                 CPS:tl.constexpr,CMS:tl.constexpr,CCS:tl.constexpr,
                 BN:tl.constexpr,BK:tl.constexpr,BR:tl.constexpr,FAST:tl.constexpr=False):
    p=tl.program_id(2)
    rn=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.program_id(1)*BK+tl.arange(0,BK)
    rf=tl.arange(0,BK//E)
    re=tl.arange(0,E)
    rb=tl.arange(0,BR)
    first_f=(tl.program_id(1)*BK)//E
    f=first_f+rf
    dim,width=tl.load(EDIM+p),tl.load(WIDTH+p)
    numeric_tile=tl.program_id(1)*BK<F*E
    acc=tl.zeros((BN,BK),tl.float32)
    if numeric_tile:
        ew=tl.load(EW+p*F*(E-1)+f[:,None]*(E-1)+re[None,:]-1,
                   (f[:,None]<F)&(re[None,:]>0),other=0)*6.283185307179586
        eb=tl.load(EB+p*F*(E-1)+f[:,None]*(E-1)+re[None,:]-1,
                   (f[:,None]<F)&(re[None,:]>0),other=0)*6.283185307179586
        original=f[:,None]*E+re[None,:]
        aw=tl.load(AW+p*F*E+original,f[:,None]<F,other=0)
        ab=tl.load(AB+p*F*E+original,f[:,None]<F,other=0)
        for group in range(tl.cdiv(M,BR)):
            m=group*BR+rb
            x=tl.load(X+p*XPS+m[:,None]*XMS+f[None,:]*XFS,
                      (m[:,None]<M)&(f[None,:]<F),other=0)
            arg=tl.fma(x[:,:,None],ew[None,:,:],eb[None,:,:])
            emb=tl.where(re[None,None,:]==0,x[:,:,None],_cos(arg,FAST))
            val=tl.fma(aw[None,:,:],emb,ab[None,:,:])
            val=tl.where((re[None,None,:]<dim)&(f[None,:,None]<F)&(m[:,None,None]<M),val,0.)
            val=tl.reshape(val,(BR,BK)).to(tl.bfloat16)
            dy=tl.load(DY+p*M*N+m[None,:]*N+rn[:,None],
                       (m[None,:]<M)&(rn[:,None]<width),other=0).to(tl.bfloat16)
            acc=tl.dot(dy,val,acc)
    else:
        for group in range(tl.cdiv(M,BR)):
            m=group*BR+rb
            val=tl.load(C+p*CPS+m[:,None]*CMS+(k[None,:]-F*E)*CCS,
                        (m[:,None]<M)&(k[None,:]<K),other=0).to(tl.bfloat16)
            dy=tl.load(DY+p*M*N+m[None,:]*N+rn[:,None],
                       (m[None,:]<M)&(rn[:,None]<width),other=0).to(tl.bfloat16)
            acc=tl.dot(dy,val,acc)
    tl.store(DW+p*N*K+rn[:,None]*K+k[None,:],acc.to(tl.bfloat16).to(tl.float32),
             (rn[:,None]<N)&(k[None,:]<K))



@triton.jit
def _dx_features(X,EW,EB,AW,W,DY,EDIM,WIDTH,DX,PAW,PAB,PEW,PEB,
                  M:tl.constexpr,N:tl.constexpr,F:tl.constexpr,E:tl.constexpr,
                  K:tl.constexpr,CHUNKS:tl.constexpr,
                  XPS:tl.constexpr,XMS:tl.constexpr,XFS:tl.constexpr,
                  BM:tl.constexpr,BF:tl.constexpr,BN:tl.constexpr,FAST:tl.constexpr=False):
    p=tl.program_id(2)
    chunk=tl.program_id(1)
    f=tl.program_id(0)*BF+tl.arange(0,BF)
    m=chunk*BM+tl.arange(0,BM)
    e=tl.arange(0,E)
    k=tl.program_id(0)*BF*E+tl.arange(0,BF*E)
    rn=tl.arange(0,BN)
    dim,width=tl.load(EDIM+p),tl.load(WIDTH+p)
    acc=tl.zeros((BM,BF*E),tl.float32)
    for group in range(tl.cdiv(N,BN)):
        n=group*BN+rn
        # All BF features share each [BM,BN] dY tile.
        dy=tl.load(DY+p*M*N+m[:,None]*N+n[None,:],
                   (m[:,None]<M)&(n[None,:]<width),other=0).to(tl.bfloat16)
        w=tl.load(W+p*N*K+n[:,None]*K+k[None,:],
                  (n[:,None]<N)&(k[None,:]<F*E),other=0).to(tl.bfloat16)
        acc=tl.dot(dy,w,acc)
    de=tl.reshape(acc.to(tl.bfloat16).to(tl.float32),(BM,BF,E))
    de=tl.where((e[None,None,:]<dim)&(f[None,:,None]<F)&(m[:,None,None]<M),de,0.)
    x=tl.load(X+p*XPS+m[:,None]*XMS+f[None,:]*XFS,
              (m[:,None]<M)&(f[None,:]<F),other=0)
    ew=tl.load(EW+p*F*(E-1)+f[:,None]*(E-1)+e[None,:]-1,
               (f[:,None]<F)&(e[None,:]>0),other=0)*6.283185307179586
    eb=tl.load(EB+p*F*(E-1)+f[:,None]*(E-1)+e[None,:]-1,
               (f[:,None]<F)&(e[None,:]>0),other=0)*6.283185307179586
    aw=tl.load(AW+p*F*E+f[:,None]*E+e[None,:],f[:,None]<F,other=0)
    arg=tl.fma(x[:,:,None],ew[None,:,:],eb[None,:,:])
    emb=tl.where(e[None,None,:]==0,x[:,:,None],_cos(arg,FAST))
    gcos=de*aw[None,:,:]
    garg=(-_sin(arg,FAST))*gcos
    garg=tl.where(e[None,None,:]>0,garg,0.)
    dx=tl.sum(garg*ew[None,:,:]+tl.where(e[None,None,:]==0,gcos,0.),2)
    tl.store(DX+p*M*F+m[:,None]*F+f[None,:],dx,(m[:,None]<M)&(f[None,:]<F))
    dest=((p*F+f[:,None])*CHUNKS+chunk)*E+e[None,:]
    tl.store(PAW+dest,tl.sum(de*emb,0),f[:,None]<F)
    tl.store(PAB+dest,tl.sum(de,0),f[:,None]<F)
    tl.store(PEW+dest,tl.sum(garg*x[:,:,None],0),f[:,None]<F)
    tl.store(PEB+dest,tl.sum(garg,0),f[:,None]<F)


@triton.jit
def _trig_probe(THETA,COS,SIN,SIZE:tl.constexpr,FAST:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    t=tl.load(THETA+i,i<SIZE,other=0)
    tl.store(COS+i,_cos(t,FAST),i<SIZE)
    tl.store(SIN+i,_sin(t,FAST),i<SIZE)


def trig_values(theta, fast=False, audit=False):
    """FP32 trig-only oracle probe for actual and stress theta ranges."""
    theta=theta.contiguous()
    c=torch.empty_like(theta); s=torch.empty_like(theta)
    kernel=_trig_probe[(triton.cdiv(theta.numel(),256),)](
        theta,c,s,theta.numel(),fast,256,num_warps=4,enable_fp_fusion=False,
    )
    result=(c,s)
    return (result,{'trig':_audit(kernel),'fast':fast}) if audit else result


def _audit(kernel):
    metadata = kernel.metadata._asdict() if hasattr(kernel.metadata,'_asdict') else vars(kernel.metadata)
    ptx=kernel.asm.get('ptx','')
    ttgir=kernel.asm.get('ttgir','')
    return {
        'name':getattr(kernel,'name',None),
        'n_regs':getattr(kernel,'n_regs',None),'n_spills':getattr(kernel,'n_spills',None),
        'metadata':{k:str(v) if not isinstance(v,(str,int,float,bool,type(None),list,tuple,dict)) else v for k,v in metadata.items()},
        'layout_encodings':list(dict.fromkeys(line.strip() for line in ttgir.splitlines() if '#ttg.' in line and ('blocked' in line or 'slice' in line or 'mma' in line))),
        'ptx_counts':{name:len(re.findall(pattern,ptx)) for name,pattern in {
            'ld_global':r'ld\.global','ld_global_v2':r'ld\.global[^;\n]*\.v2\.',
            'ld_global_v4':r'ld\.global[^;\n]*\.v4\.', 'ld_local':r'ld\.local','st_local':r'st\.local',
            'shfl':r'shfl\.sync','mma':r'mma\.sync','sin_approx':r'sin\.approx','cos_approx':r'cos\.approx',
        }.items()},
        'ttgir':ttgir,'ptx':ptx,
    }


def forward(inputs, candidate=DEFAULT_CANDIDATE, audit=False):
    x,cat,ew,eb,aw,ab,w,bias,dimensions,widths=inputs
    cfg=CANDIDATES[candidate]
    p,m,f=x.shape; n,k=w.shape[-2:]; e=aw.shape[-1]
    bm,bn,bk,warps,stages=cfg['fwd']
    y=torch.empty((p,m,n),dtype=torch.bfloat16,device=x.device)
    fn=old._implicit_embedding_gemm if cfg['layout']=='flat' else _fwd_features if cfg['layout']=='feature' else _fwd_compact
    extra={'FAST':cfg.get('fast_trig',False)} if cfg['layout']!='flat' else {}
    kernel=fn[(triton.cdiv(m,bm),triton.cdiv(n,bn),p)](
        x,cat,ew,eb,aw,ab,w,bias,dimensions,widths,y,
        m,n,f,e,k,cat.shape[-1],*x.stride(),*cat.stride(),bm,bn,bk,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False,**extra,
    )
    return (y,{'forward':_audit(kernel),'candidate':candidate,'config':cfg}) if audit else y


def backward(inputs, dy, candidate=DEFAULT_CANDIDATE, audit=False):
    x,cat,ew,eb,aw,ab,w,bias,dimensions,widths=inputs
    cfg=CANDIDATES[candidate]
    p,m,f=x.shape; n,k=w.shape[-2:]; e=aw.shape[-1]
    bn,bk,br,warps,stages=cfg['dw']
    dy=dy.contiguous()
    dw=torch.empty_like(w)
    fn=_dw_features if cfg['layout']=='feature' and (f*e)%bk==0 else old_full._implicit_dw
    extra_dw={'FAST':cfg.get('fast_trig',False)} if fn is _dw_features else {}
    kd=fn[(triton.cdiv(n,bn),triton.cdiv(k,bk),p)](
        x,cat,ew,eb,aw,ab,dy,dimensions,widths,dw,
        m,n,f,e,k,cat.shape[-1],*x.stride(),*cat.stride(),bn,bk,br,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False,**extra_dw,
    )
    bm,bnx,wx,sx=cfg['dx']; chunks=triton.cdiv(m,bm)
    partials=[torch.empty((p,f,chunks,e),dtype=torch.float32,device=x.device) for _ in range(4)]
    dx=torch.empty((p,m,f),dtype=torch.float32,device=x.device)
    # Keep the grouped dX tile at most 128 embedding channels on Ampere.
    # E32 retains its measured BF4 tile; E64 uses BF2 to fit shared memory.
    bf=min(cfg.get('dx_features',1), max(1,128//e))
    if bf>1:
        kx=_dx_features[(triton.cdiv(f,bf),chunks,p)](
            x,ew,eb,aw,w,dy,dimensions,widths,dx,*partials,
            m,n,f,e,k,chunks,*x.stride(),bm,bf,bnx,
            num_warps=wx,num_stages=sx,enable_fp_fusion=False,FAST=cfg.get('fast_trig',False),
        )
    else:
        kx=old_full._embedding_dx_params[(f,chunks,p)](
            x,ew,eb,aw,w,dy,dimensions,widths,dx,*partials,
            m,n,f,e,k,chunks,*x.stride(),bm,max(16,triton.next_power_of_2(e)),bnx,
            num_warps=wx,num_stages=sx,enable_fp_fusion=False,
        )
    daw,dab,dew,deb=[a.sum(2) for a in partials]
    dew=dew[...,1:]*(2*torch.pi); deb=deb[...,1:]*(2*torch.pi)
    mask=torch.arange(n,device=x.device)[None]<widths[:,None]
    db=(dy.float()*mask[:,None]).sum(1).bfloat16().float()
    result=(dx,None,dew,deb,daw,dab,dw,db,None,None)
    return (result,{'dW':_audit(kd),'dX_params':_audit(kx),'candidate':candidate,'config':cfg}) if audit else result


class TunedFirst(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,cat,ew,eb,aw,ab,w,bias,dimensions,widths,candidate):
        inputs=(x,cat,ew,eb,aw,ab,w,bias,dimensions,widths)
        ctx.save_for_backward(*inputs); ctx.candidate=candidate
        return forward(inputs,candidate)

    @staticmethod
    def backward(ctx,dy):
        if ctx.needs_input_grad[1]:
            result=_REFERENCE_FIRST.backward(ctx,dy)
        else:
            result=backward(ctx.saved_tensors,dy,ctx.candidate)
        return (*(v if ctx.needs_input_grad[i] else None for i,v in enumerate(result)),None)


def first(*inputs,candidate=DEFAULT_CANDIDATE):
    return TunedFirst.apply(*inputs,candidate)


def install():
    candidate=os.environ.get('TABPACK_H3_TUNED_CASE',DEFAULT_CANDIDATE)
    if candidate not in CANDIDATES:
        raise ValueError(f'Unknown H3 candidate: {candidate}')
    class Selected:
        @staticmethod
        def apply(*inputs):
            return first(*inputs,candidate=candidate)
    old.FusedFirst=Selected
    old.install()
