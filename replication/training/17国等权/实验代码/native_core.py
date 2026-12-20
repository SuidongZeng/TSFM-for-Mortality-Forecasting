import sys,hashlib
from pathlib import Path
import torch
from .demographic import attach_after,create_supplement

def load(base):
    runtime=Path(__import__('os').environ.get('TIMESFM_RUNTIME',base['runtime']))
    sys.path.insert(0,str(runtime.parent if runtime.is_absolute() else Path(__file__).resolve().parents[2]/'Agent'))
    from timesfm3_runtime import load_model,CHECKPOINT
    with (CHECKPOINT/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['weights_sha256']
    net=load_model().model.requires_grad_(False).eval()
    assert (net.input_patch_len,net.output_patch_len,net._stitching_extract_len)==(32,64,64)
    assert net.use_stitching and net.use_variate_attention and net.use_linear_detrending
    return net

def metadata(L,r,g,h=15):
    assert h==15
    # Native context is left-padded. The last observation of each block is valid.
    ends=list(range(-32*((L-1)//32),1,32))
    assert ends[-1]==0 and ends[0]>=1-L
    return dict(ages=[list(range(20,101))],country=[r],sex=[g],lengths=[L],
        horizons=[h],years_rel=[ends+[-1000,-1000]])

def call(net,mod,x,r,g,h=15):
    assert x.shape[:2]==(1,81)
    md=metadata(x.size(-1),r,g,h)
    # All 15 outputs come from the last observed token. CPM changes only
    # later, unused tokens and its zero-variance sqrt can give NaN gradients.
    flag=net.use_iterative_cpm_revin
    try:
        if torch.is_grad_enabled():
            assert h<=net.input_patch_len==32
            net.use_iterative_cpm_revin=False
        with attach_after(net.pre_transformer_resblock,mod,lambda z:md):
            return net.decode.__wrapped__(net,x,horizon=h)
    finally:
        net.use_iterative_cpm_revin=flag
