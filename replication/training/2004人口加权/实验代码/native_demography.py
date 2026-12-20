"""Fixed window-relative cohort phases, aligned before native 32-year patching."""
from contextlib import contextmanager
import numpy as np
import torch
from torch import nn
from scipy.interpolate import BSpline


class Demography(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.ages=tuple(range(cfg['ages'][0],cfg['ages'][1]+1))
        knots=[0]*4+list(range(10,100,10))+[100]*4
        basis=BSpline.design_matrix(np.arange(101),knots,3).toarray()
        self.register_buffer('basis',torch.tensor(basis,dtype=torch.float32),persistent=False)
        self.register_buffer('periods',torch.tensor(cfg['demography']['periods'],dtype=torch.float64),persistent=False)
        self.country=nn.Embedding(len(cfg['population_codes']),32)
        self.sex=nn.Embedding(2,8)
        self.project=nn.Linear(309,1280,bias=False)
        nn.init.zeros_(self.project.weight)

    def cohort(self,ages,length):
        # Origin: first observed year and minimum age of the window.
        t=torch.arange(length,device=ages.device)
        coord=t[None,:]-(ages-ages.min())[:,None]
        phase=coord[...,None]*(2*torch.pi/self.periods)
        enc=torch.stack([phase.sin(),phase.cos()],-1).flatten(-2).float()
        enc=nn.functional.pad(enc,(0,0,(-length)%32,0))
        return enc.reshape(len(ages),-1,32,8)

    def forward(self,z,length,country,sex,ages=None):
        ages=torch.as_tensor(self.ages if ages is None else ages,device=z.device)
        cohorts=self.cohort(ages,length).flatten(-2)
        na,n,_=cohorts.shape
        assert z.shape==(1,na,n+2,1280)
        static=torch.cat([self.basis[ages],self.country.weight[country].expand(na,-1),
                          self.sex.weight[sex].expand(na,-1)],-1)
        features=torch.cat([static[:,None,:].expand(-1,n,-1),cohorts],-1)
        delta=self.project(features).to(z.dtype)
        return torch.cat([z[:,:,:n]+delta[None],z[:,:,n:]],dim=2)


class RankCondition(nn.Module):
    """Per-age channel multipliers shared by the native LoRA branches."""
    def __init__(self,cfg):
        super().__init__()
        assert cfg['rank']==4 and cfg['ages']==[20,100]
        knots=[0]*4+list(range(10,100,10))+[100]*4
        basis=BSpline.design_matrix(np.arange(20,101),knots,3).toarray()
        self.register_buffer('basis',torch.tensor(basis,dtype=torch.float32),persistent=False)
        condition=cfg['condition']
        self.country=nn.Embedding(len(cfg['population_codes']),condition['country'])
        self.sex=nn.Embedding(2,condition['sex'])
        width=basis.shape[1]+self.country.embedding_dim+self.sex.embedding_dim
        self.project=nn.Linear(width,cfg['rank'])
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self,country,sex):
        x=torch.cat([self.basis,self.country.weight[country].expand(81,-1),
                     self.sex.weight[sex].expand(81,-1)],dim=-1)
        return 1+self.project(x)


class LayerCondition(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        assert cfg['rank']==4
        self.country=nn.Embedding(len(cfg['population_codes']),4)
        self.sex=nn.Embedding(2,4)
        nn.init.ones_(self.country.weight)
        nn.init.ones_(self.sex.weight)

    def forward(self,country,sex):
        return (self.country.weight[country].expand(81,-1),
                self.sex.weight[sex].expand(81,-1))


class Covariates(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.mode=cfg['covariates']['mode']
        if self.mode=='SharedPrompt':
            self.prompt=nn.Parameter(torch.empty(1,1,1,1280))
            nn.init.normal_(self.prompt,std=cfg['covariates']['init_std'])
            return
        knots=[0]*4+list(range(10,100,10))+[100]*4
        basis=BSpline.design_matrix(np.arange(20,101),knots,3).toarray()
        self.register_buffer('basis',torch.tensor(basis,dtype=torch.float32),persistent=False)
        self.country=nn.Embedding(len(cfg['population_codes']),8)
        self.sex=nn.Embedding(2,4)
        self.project=nn.Linear(25,2560 if self.mode=='FiLM' else 1280,bias=False)
        if self.mode!='Prompt':
            nn.init.zeros_(self.project.weight)

    def forward(self,c,g):
        features=torch.cat((self.basis,self.country.weight[c].expand(81,-1),
                            self.sex.weight[g].expand(81,-1)),dim=-1)
        return self.project(features)[None,:,None,:]

    @contextmanager
    def inject(self,net,c,g):
        v=self.prompt.expand(1,81,1,-1) if self.mode=='SharedPrompt' else self(c,g)
        stack=net.transformer_stack
        def film(module,args,z):
            scale,shift=v.to(z.dtype).chunk(2,-1)
            return z*(1+scale)+shift
        def prefix(module,args):
            z,mask=args
            return torch.cat((v.to(z.dtype),z),2),torch.nn.functional.pad(mask,(1,0),value=False)
        def strip(module,args,result):
            z,cache,masks=result
            return z[:,:,1:,:].contiguous(),cache,[m[...,1:,1:] if m is not None else m for m in masks]
        def add(module,args):
            z,mask=args
            return z+v.to(z.dtype),mask
        if self.mode=='Static':
            handles=[stack.register_forward_pre_hook(add)]
        elif self.mode=='FiLM':
            handles=[ln.register_forward_hook(film) for layer in list(stack.layers)[:2]
                     for ln in (layer.pre_seq_attn_ln,layer.pre_var_attn_ln)]
        else:
            assert self.mode in ('Prompt','SharedPrompt')
            handles=[stack.register_forward_pre_hook(prefix),stack.register_forward_hook(strip)]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


@contextmanager
def window(net,mods,length,country,sex):
    if 'covariates' in mods:
        with mods['covariates'].inject(net,country,sex):
            yield
        return
    if 'condition' in mods:
        gate=mods['condition'](country,sex)
        branches=[m for name,m in mods.items() if name!='condition' and (not isinstance(gate,tuple) or hasattr(m,'condition_layer'))]
        try:
            for m in branches:
                m.gate=gate[m.condition_layer] if isinstance(gate,tuple) else gate
            yield
        finally:
            for m in branches:
                m.gate=None
        return
    if 'demography' not in mods:
        yield
        return
    def inject(module,args,z):
        return mods['demography'](z,length,country,sex)
    handle=net.pre_transformer_resblock.register_forward_hook(inject)
    try:
        yield
    finally:
        handle.remove()
