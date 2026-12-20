import sys, json, time, hashlib
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
from .demographic import create_supplement,attach_after

# One annual point has identically zero within-patch variance.
# Avoid the undefined derivative of sqrt(0) in the native CPM update.
def annual_stats(n, mu, sigma, x, masks):
    assert x.shape[-1]==1
    obs=x[...,0]
    count=n+1
    mean=(n*mu+obs)/count
    var=(n*sigma*sigma+n*(mu-mean)*(mu-mean)+(obs-mean)*(obs-mean))/count
    std=torch.where(var>0, var.clamp_min(1e-30).sqrt(),0.)
    return count,mean,std

def load(base, output_hook=None):
    sys.path.insert(0,str(Path(base['runtime']).parent))
    from timesfm3_runtime import load_model, CHECKPOINT
    from timesfm3.torch import cpm_revin_refine as cpm
    with (CHECKPOINT/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['weights_sha256']
    net=load_model().model.requires_grad_(False).eval()
    net.input_patch_len,net.output_patch_len,net._stitching_extract_len=1,2,2
    net.pre_transformer_resblock.register_forward_pre_hook(lambda m,a:(a[0].repeat_interleave(32,-1),))
    net.output_head.register_forward_hook(output_hook if output_hook is not None else lambda m,a,z:z.unflatten(-1,(64,9))[...,[15,47],:].flatten(-2))
    for layer in net.transformer_stack.layers:
        fn=layer.forward
        def wrapped(*args,fn=fn):
            if torch.is_grad_enabled():
                return checkpoint(fn,*args,use_reentrant=True,preserve_rng_state=True)
            return fn(*args)
        layer.forward=wrapped
    # Isolate one-point stats to CPM only, leaving history masking untouched.
    import types
    original=cpm.cpm_iterative_revin_refine
    ns=original.__globals__.copy()
    ns['util']=types.SimpleNamespace(**{**vars(cpm.util),'update_running_stats':annual_stats})
    net.annual_refine=types.FunctionType(original.__code__,ns,original.__name__,original.__defaults__,original.__closure__)
    net.annual_refine.__kwdefaults__=original.__kwdefaults__
    return net

def call(net,mod,x,r,g,h=15):
    from timesfm3.torch import cpm_revin_refine as cpm
    L=x.size(-1)
    meta=dict(ages=[list(range(20,101))], country=[r],sex=[g], lengths=[L], horizons=[h],
              years_rel=[list(range(1-L,h+1))])
    original=cpm.cpm_iterative_revin_refine
    try:
        if torch.is_grad_enabled():
            cpm.cpm_iterative_revin_refine=net.annual_refine
        with attach_after(net.pre_transformer_resblock,mod,lambda z:meta):
            return net.decode.__wrapped__(net,x,horizon=h)
    finally:
        cpm.cpm_iterative_revin_refine=original

if __name__=='__main__':
    torch.manual_seed(42)
    net=load(json.loads(Path('实验配置/base.json').read_text()))
    _,m=create_supplement(['demo'],'cuda')
    x=torch.randn(1,81,26,device='cuda')-4
    with torch.no_grad():
        y=net.decode(x,horizon=15)
        m.scale=0
        assert torch.equal(y,call(net,m,x,0,0))
        m.scale=.01
        ref=call(net,m,x,0,0)
    for _ in range(3):
        t=time.time()
        m.zero_grad()
        z=call(net,m,x,0,0)
        print('forward', (z-ref).abs().max().item(),time.time()-t)
        z.sort(-1).values[...,4].mean().backward()
        print('seconds', [p.grad.norm().item() for p in m.parameters()],time.time()-t,torch.cuda.max_memory_allocated()/2**30)


