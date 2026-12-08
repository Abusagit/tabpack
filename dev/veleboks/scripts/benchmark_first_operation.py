"""Isolate the real Homecredit first operation; no synthetic shapes/upstream."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def copy_layout(t, device):
    import torch
    size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    base = torch.zeros(size, dtype=t.dtype, device=device)
    result = base.as_strided(t.shape, t.stride())
    result.copy_(t.detach())
    return result


def embedding(x, ew, eb, aw, ab, dimensions):
    import torch
    e = aw.shape[-1]
    mask = (torch.arange(e, device=x.device)[None] < dimensions[:, None]).float()[:, None]
    a, b = aw * mask, ab * mask
    phase = torch.addcmul((eb * (2 * torch.pi))[:, None], (ew * (2 * torch.pi))[:, None], x[..., None])
    values = torch.cat((x[..., None], phase.cos()), -1)
    return torch.addcmul(b[:, None], a[:, None], values)


def eager_first(inputs, embed=embedding, hook=None):
    import torch
    x, cat, ew, eb, aw, ab, w, bias, dimensions, widths = inputs
    em = embed(x, ew, eb, aw, ab, dimensions)
    if hook:
        em.register_hook(hook)
    values = torch.cat((em.flatten(-2), cat), -1)
    y = torch.baddbmm(bias[:, None], values, w.mT)
    return y * (torch.arange(w.shape[1], device=w.device)[None] < widths[:, None])[:, None].to(y.dtype)


def params(inputs, family):
    return list(inputs[2:8]) if family == 'first' else list(inputs[1:5])


def leaf_inputs(tensors, family, need_x=False):
    result = []
    wanted = {2, 3, 4, 5, 6, 7} if family == 'first' else {1, 2, 3, 4}
    if need_x:
        wanted.add(0)
    for i, t in enumerate(tensors):
        result.append(t.detach().requires_grad_(i in wanted))
    return tuple(result)


def clear(inputs):
    for t in inputs:
        t.grad = None


def step(fn, inputs, dy):
    import torch
    with torch.autocast('cuda', torch.bfloat16):
        y = fn(inputs)
    y.backward(dy)
    return y


def reference(fn, tensors, dy, family):
    inputs = leaf_inputs(tensors, family, True)
    y = step(fn, inputs, dy)
    result = {'output': y.detach().clone(), 'gradients': {str(i): t.grad.detach().clone() for i, t in enumerate(inputs) if t.requires_grad}}
    clear(inputs)
    return result


def metric(actual, expected):
    import torch
    a, b = actual.detach().float(), expected.float()
    norm = float(b.norm())
    delta = a - b
    return {'relative_l2': float(delta.norm()) / max(norm, 1e-20), 'reference_l2': norm, 'max_abs': float(delta.abs().max()), 'finite': bool(torch.isfinite(a).all())}


def check(fn, tensors, dy, family, ref):
    inputs = leaf_inputs(tensors, family, True)
    y = step(fn, inputs, dy)
    output = metric(y, ref['output'])
    gradients = {str(i): metric(t.grad, ref['gradients'][str(i)]) for i, t in enumerate(inputs) if t.requires_grad}
    passed = output['finite'] and output['relative_l2'] <= 5e-4
    passed = passed and all(v['finite'] and (v['relative_l2'] <= 1e-3 or (v['reference_l2'] < 1e-12 and v['max_abs'] <= 1e-10)) for v in gradients.values())
    clear(inputs)
    return {'passed': bool(passed), 'output': output, 'gradients': gradients, 'thresholds': {'output_relative_l2': 5e-4, 'fixed_upstream_gradient_relative_l2': 1e-3}}


def timing(fn, tensors, dy, family, warmup, samples):
    import torch
    inputs = leaf_inputs(tensors, family)
    for _ in range(warmup):
        clear(inputs)
        step(fn, inputs, dy)
    clear(inputs)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    data = []
    for _ in range(samples):
        clear(inputs)
        torch.cuda.synchronize()
        f0, f1, b1 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start = time.perf_counter()
        f0.record()
        with torch.autocast('cuda', torch.bfloat16):
            y = fn(inputs)
        f1.record()
        y.backward(dy)
        b1.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - start) * 1000
        data.append({'forward_ms': f0.elapsed_time(f1), 'backward_ms': f1.elapsed_time(b1), 'total_cuda_ms': f0.elapsed_time(b1), 'wall_ms': wall})
    peak = torch.cuda.max_memory_allocated() - before
    clear(inputs)
    return {'samples': data, 'mean': {k: statistics.fmean(s[k] for s in data) for k in data[0]}, 'median': {k: statistics.median(s[k] for s in data) for k in data[0]}, 'peak_over_fixture_reference_mib': peak / 2**20, 'requires_raw_input_gradient': False}


def dump_audit(value, folder):
    folder.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, entry in value.items():
        if isinstance(entry, dict) and 'ptx' in entry:
            entry = dict(entry)
            for kind in ('ptx', 'ttgir'):
                (folder / f'{key}.{kind}').write_text(entry.pop(kind, ''))
        summary[key] = entry
    (folder / 'metadata.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')


def profile(fn, tensors, dy, family, out):
    import torch
    inputs = leaf_inputs(tensors, family)
    clear(inputs)
    for _ in range(3):
        clear(inputs)
        step(fn, inputs, dy)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True, profile_memory=False, with_stack=False) as prof:
        for _ in range(3):
            clear(inputs)
            with torch.profiler.record_function(f'{family}/forward'):
                with torch.autocast('cuda', torch.bfloat16):
                    y = fn(inputs)
            with torch.profiler.record_function(f'{family}/backward'):
                y.backward(dy)
        torch.cuda.synchronize()
    out.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(out / 'trace.json'))
    (out / 'operators.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=60))
    clear(inputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('../output/micro'))
    p.add_argument('--samples', type=int, default=40)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--first-candidates', nargs='*')
    p.add_argument('--embedding-candidates', nargs='*')
    p.add_argument('--no-profile', action='store_true')
    a = p.parse_args(); out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    import torch
    from common.run import setup_torch, environment
    from dev.veleboks.hypotheses import h3_tuned, h3_wide_full, embedding_warp
    setup_torch({})
    if not a.fixture.exists():
        from dev.veleboks.scripts.capture_first_operation import capture
        a.fixture = capture(out / 'fallback-fixture')
    saved = torch.load(a.fixture, map_location='cpu', weights_only=False)
    tensors = tuple(copy_layout(t, 'cuda') for t in saved['inputs'])
    dy = copy_layout(saved['dy'], 'cuda')
    assert tuple(tensors[0].shape) == (16, 256, 612) and tuple(tensors[6].shape) == (16, 512, 20061)
    phases = torch.addcmul((tensors[3] * (2*torch.pi))[:,None], (tensors[2]*(2*torch.pi))[:,None], tensors[0][...,None])
    phi_stats = {'max_abs': float(phases.abs().max()), 'nonfinite': int((~torch.isfinite(phases)).sum()), 'outside_libdevice_huge_arg_threshold': int((phases.abs() > 105615).sum())}
    del phases
    trig_checks = {}
    for label, limit in [('actual_range', phi_stats['max_abs']), ('stress_4096', 4096.0), ('stress_huge', 1e6)]:
        theta = torch.linspace(-limit, limit, 100001, device='cuda', dtype=torch.float32)
        precise = h3_tuned.trig_values(theta, fast=False)
        approximate = h3_tuned.trig_values(theta, fast=True)
        trig_checks[label] = {'range': [-limit,limit], 'cos': metric(approximate[0],precise[0]), 'sin': metric(approximate[1],precise[1])}
    del theta, precise, approximate
    compiled_embedding = torch.compile(embedding)
    first_functions = {'eager': eager_first, 'compiled_embeddings': lambda x: eager_first(x, compiled_embedding), 'old_fused': lambda x: h3_wide_full.WideFullFirst.apply(*x)}
    candidates = a.first_candidates if a.first_candidates is not None else list(h3_tuned.CANDIDATES)
    for name in candidates:
        first_functions['tuned/' + name] = lambda x, name=name: h3_tuned.first(*x, candidate=name)
    # Exact same state and actual downstream gradient. Preserve concat-narrow strides.
    embedding_gradient = {}
    def save_embedding_gradient(grad):
        embedding_gradient['value'] = copy_layout(grad, 'cuda')
        embedding_gradient['stride'] = list(grad.stride())
    temp = leaf_inputs(tensors, 'first')
    with torch.autocast('cuda', torch.bfloat16):
        temp_y = eager_first(temp, hook=save_embedding_gradient)
    temp_y.backward(dy)
    del temp_y
    edy = embedding_gradient['value']
    clear(temp); del temp
    em_tensors = (tensors[0], *tensors[2:6], tensors[8])
    embedding_functions = {'eager': lambda x: embedding(*x), 'compiled': lambda x: compiled_embedding(*x)}
    em_candidates = a.embedding_candidates if a.embedding_candidates is not None else list(embedding_warp.CANDIDATES)
    for name in em_candidates:
        variant = embedding_warp.make_variant(name)
        embedding_functions['warp/' + name] = lambda x, variant=variant: variant(*x)
    summary = {'fixture': str(a.fixture), 'fixture_sha256': hashlib.sha256(a.fixture.read_bytes()).hexdigest(), 'fixture_metadata': saved['metadata'], 'environment': environment(), 'phase_range': phi_stats, 'trig_checks': trig_checks, 'embedding_dy': {'shape':list(edy.shape),'stride':list(edy.stride()),'source':'reconstructed by original first op on exact saved state and captured actual first-output upstream gradient'}, 'samples_per_round':a.samples,'warmup_per_case':a.warmup,'orders':'forward then reverse; timings exclude compilation and gradient clearing; CPU wall and CUDA-event phases recorded','families':{},'embedding_capabilities':embedding_warp.capabilities()}
    monitor_file = (out / 'processes.log').open('w')
    monitor = subprocess.Popen(['nvidia-smi','pmon','-i',os.environ['CUDA_VISIBLE_DEVICES'],'-s','u','-d','1'],stdout=monitor_file,stderr=subprocess.STDOUT)
    try:
        with torch._functorch.config.patch(backward_pass_autocast='off'):
            for family, functions, data, grad in [('first',first_functions,tensors,dy),('embeddings',embedding_functions,em_tensors,edy)]:
                print('[micro] family',family,flush=True)
                ref = reference(functions['eager'],data,grad,family)
                results = {}; summary['families'][family] = results
                for name, fn in functions.items():
                    print('[micro] checking',family,name,flush=True)
                    try:
                        correctness = check(fn,data,grad,family,ref)
                        results[name] = {'correctness':correctness,'rounds':[]}
                        if correctness['passed']:
                            results[name]['rounds'].append(timing(fn,data,grad,family,a.warmup,a.samples))
                        else:
                            print('[micro] REJECT precision',name,correctness,flush=True)
                    except Exception as error:
                        if 'illegal memory access' in str(error).lower():
                            raise
                        results[name] = {'error':repr(error),'traceback':traceback.format_exc()}
                        print('[micro] FAILED',name,repr(error),flush=True)
                    clear(data); gc.collect(); torch.cuda.empty_cache()
                    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')
                for name, fn in reversed(list(functions.items())):
                    if not results[name].get('correctness',{}).get('passed'):
                        continue
                    print('[micro] round2',family,name,flush=True)
                    results[name]['rounds'].append(timing(fn,data,grad,family,a.warmup,a.samples))
                    rows=[x for r in results[name]['rounds'] for x in r['samples']]
                    results[name]['mean']={k:statistics.fmean(s[k] for s in rows) for k in rows[0]}
                    results[name]['median']={k:statistics.median(s[k] for s in rows) for k in rows[0]}
                    print('[micro]',family,name,results[name]['mean'],flush=True)
                if family=='first':
                    for name in candidates:
                        if results.get('tuned/'+name,{}).get('correctness',{}).get('passed'):
                            _, fw = h3_tuned.forward(tensors,name,audit=True)
                            _, bw = h3_tuned.backward(tensors,dy,name,audit=True)
                            dump_audit({**fw,**bw},out/'audit'/name)
                else:
                    embedding_warp.audit(directory=out/'audit'/'embeddings')
                    (out/'audit'/'embeddings'/'metadata.json').write_text(json.dumps(embedding_warp.audit(),indent=2,default=str)+'\n')
                accepted=[(n,r) for n,r in results.items() if 'mean' in r]
                if accepted:
                    best=min(accepted,key=lambda item:item[1]['mean']['wall_ms'])[0]
                    summary.setdefault('best',{})[family]=best
                    if not a.no_profile:
                        chosen=list(dict.fromkeys(['eager',best]+(['compiled_embeddings','old_fused'] if family=='first' else ['compiled'])))
                        for name in chosen:
                            if name in results and 'mean' in results[name]:
                                profile(functions[name],data,grad,family,out/'profiles'/family/name.replace('/','-'))
                del ref
                (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')
    finally:
        monitor.terminate();monitor.wait();monitor_file.close()
    active=0
    for line in (out/'processes.log').read_text().splitlines():
        f=line.split()
        if len(f)>=5 and f[0].isdigit() and any(x.isdigit() and int(x)>0 for x in f[3:5]):
            if int(f[1]) != os.getpid():
                raise RuntimeError('Foreign GPU activity; reject all microtimings: '+line)
            active+=1
    assert active
    summary['gpu_isolation_verified']=True
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')
    print('[micro] DONE',summary.get('best'),flush=True)


if __name__ == '__main__':
    main()
