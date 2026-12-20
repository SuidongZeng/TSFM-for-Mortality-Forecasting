"""Native Timestral A/B/C. Run as python -m 实验代码.timestral_abc SOURCE WEIGHTS."""
import sys, json, hashlib, random, shutil, time, math, subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.interpolate import BSpline
from safetensors.torch import save_file, load_file
from 实验数据 import lifetables as lt
from .verify import SCHEMA,expected_keys,verify

root=Path(__file__).resolve().parents[1]
source,weights=map(Path,sys.argv[1:3])
sys.path.insert(0,str(source/'src'))
from timestral import TimestralForecaster
from timestral.forecaster import pad_to_patch
from timestral.layers import TwoStreamMask
from timestral.masks import build_forecast_time_mask,build_two_stream_variate_mask,build_forecast_positions
from timestral.scaler import denormalize_quantiles

def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')

pops=SCHEMA['population_codes']
sexes=SCHEMA['sex']
pop=json.loads((root/'实验配置/weights.json').read_text(encoding='utf8'))
w=[pop[c]/sum(pop.values()) for c in pops]
assert len(w)==17 and math.isclose(sum(w),1)
base=dict(source=str(source),weights=str(weights),commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
          sha256=hashlib.file_digest((weights/'model.safetensors').open('rb'),'sha256').hexdigest())
assert base['sha256']=='1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa'
assert base['commit']=='a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff'
tau=torch.arange(1,10,device='cuda',dtype=torch.double)/10
cases={'A':([1,2],'qv'),'B':([4,8],'qv'),'C':([1,2],'qk')}

class Adapter(nn.Module):
    def __init__(self,m,case):
        super().__init__()
        t,v=cases[case]
        self.parts=nn.ModuleDict()
        self.handles=[]
        def attach(layer,key,axes='',var=False):
            def branch(name,d):
                a=nn.Linear(layer.in_features,4,bias=False)
                b=nn.Linear(4,d,bias=False)
                nn.init.zeros_(b.weight)
                self.parts[name]=nn.ModuleList([a,b])
            for axis in axes or ['']:
                branch(key+axis,768 if axes else layer.out_features)
            def hook(module,args,y):
                g=self.gate[None,:,:] if var else self.gate[:,None,:]
                def delta(axis):
                    a,b=self.parts[key+axis]
                    return 2*b(a(args[0])*g)
                if not axes:
                    return y+delta('')
                return torch.cat([z+delta(k) if k in axes else z for k,z in zip('qkv',y.chunk(3,-1))],-1)
            self.handles.append(layer.register_forward_hook(hook))
        attach(m.representation.patch_proj.hidden_layer,'hidden')
        attach(m.representation.patch_proj.residual_layer,'residual')
        attach(m.head.projection.residual_layer,'head')
        for i in t:
            attach(m.transformer.layers[i-1].attns[0].wQKV,f't{i}','qv')
        for i in (4,8):
            att=m.transformer.layers[i-1].attns[1]
            assert not att.is_time
            attach(att.wQKV,f'v{i}',v,True)
        self.country=nn.Embedding(17,8)
        self.sex=nn.Embedding(2,4)
        self.project=nn.Linear(25,4)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        knots=[0]*4+list(range(10,100,10))+[100]*4
        self.register_buffer('basis',torch.tensor(BSpline.design_matrix(np.arange(20,101),knots,3).toarray(),dtype=torch.float32))
        assert sum(p.numel() for p in self.parameters())==71032
    def condition(self,ids):
        g=torch.cat([self.basis,self.country(ids[:1]).expand(81,-1),self.sex(ids[1:]).expand(81,-1)],-1)
        self.gate=(1+self.project(g)).repeat(2,1)

def prepare(f,x,i,j,y):
    z,mask=pad_to_patch(torch.cat([x,-x]),torch.ones((162,x.shape[1]),device='cuda',dtype=torch.bool),32)
    scaled,loc,sd=f.model.scale(z,mask)
    loc,sd=loc[:,-1:,None],sd[:,-1:,None]
    cap=sd*f.quantile_real_cap_k
    return (scaled,mask,loc,sd,z.masked_fill(~mask,torch.inf).amin(1)[:,None,None]-cap,
            z.masked_fill(~mask,-torch.inf).amax(1)[:,None,None]+cap,
            torch.tensor([i,j],device='cuda'),y,torch.tensor(w[i],device='cuda',dtype=torch.double))

class Engine:
    # Pack the two signs separately; no cross-sign attention.
    def __init__(self,f,adapter,n):
        self.f=f
        self.mod=adapter
        valid=torch.ones((162,n),device='cuda',dtype=torch.bool)
        self.tm=TwoStreamMask(build_forecast_time_mask(n,1,valid,'cuda'),n)
        self.vm=build_two_stream_variate_mask(torch.arange(162,device='cuda')//81,valid,1)
        self.pos=build_forecast_positions(n,1,torch.zeros(162,device='cuda',dtype=torch.long))
        self.idx=[f.quantile_levels.index(q) for q in SCHEMA['quantiles']]
        self.width=torch.tensor([0]+list(np.diff(f.quantile_levels)),device='cuda',dtype=torch.float32)
        self.width[:10]=self.width[1:11].clone()
        self.width[10]=0
        self.graphs={}
    def forward(self,b):
        scaled,mask,loc,sd,lo,hi,ids,y,wt=b
        m=self.f.model
        self.mod.condition(ids)
        x=torch.cat([m.representation(scaled,mask),m.representation.forecast_tokens(162,1)],1)
        h=m.transformer(x,self.tm,self.vm,self.pos)
        # Native monotone head with constant widths cached on device for CUDA graph capture.
        r=m.head.projection(h[:,-1:]).reshape(162,32,21)[:,:15]
        inc=m.config.quantile_width_factor*self.width*nn.functional.softplus(r)
        mid=r[...,10:11]
        q=torch.cat([mid-inc[...,:10].flip(-1).cumsum(-1).flip(-1),mid,mid+inc[...,11:].cumsum(-1)],-1)
        q=denormalize_quantiles(q,loc,sd,True).clamp(lo,hi)
        q=(q[:81]-q[81:].flip(-1))*.5
        return q[...,2:19:2].double()
    def compute(self,b,train):
        q=self.forward(b)
        y=b[-2]
        u=y[...,None]-q
        loss=b[-1]*(torch.expm1(-u[...,4]).abs().mean()+torch.maximum(tau*u,(tau-1)*u).mean()+(torch.sigmoid(-u/.01).mean((0,1))-tau).square().mean())
        if train:
            loss.backward()
        return loss.detach(),q.detach()
    def run(self,b,train):
        with torch.set_grad_enabled(train):
            if train not in self.graphs:
                buf=tuple(z.clone() for z in b)
                params=list(self.mod.parameters())
                before=[p.grad.clone() for p in params] if train else []
                for _ in range(2):
                    ref=self.compute(buf,train)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    result=self.compute(buf,train)
                if train:
                    for p,g in zip(params,before): p.grad.copy_(g)
                graph.replay()
                torch.testing.assert_close(ref[1],result[1])
                self.graphs[train]=(graph,buf,result)
                return result
            graph,buf,result=self.graphs[train]
            for a,z in zip(buf,b): a.copy_(z)
            graph.replay()
            return result

def main(case, initial_lr=.001):
    low_lr=round(initial_lr/10,10)
    tag=datetime.now().strftime('%Y%m%d_%H%M%S')+'_Timestral_'+case+'_JointCal'+('_LR1e4' if initial_lr==.0001 else '')
    run=root/'实验记录'/tag
    logs=run/'logs'
    logs.mkdir(parents=True)
    shutil.copyfile(__file__,logs/'timestral_abc.py')
    rec=dict(run=tag,base=base,parent=None,excluded_pops=list(lt.EXCLUDED_POPS))
    write(run/'run.json',rec)
    cfg=dict(case=case,time_qv=cases[case][0],variate=[4,8],variate_axes=cases[case][1],rank=4,alpha=8,condition=248,
             seed=42,weight_decay=.01,batch=17,shuffle='global',population=pop,population_codes=pops,sex=sexes,
             ages=[20,100],loss='mape_fraction + mean_log_pinball + GroupCal',train_origins=[1964,1969,1974],
             validation=[1990,2004],refit_origins=list(range(1964,1990,5)),forecast=[2005,2019],epochs=20,patience=3,
             lr=[initial_lr,low_lr],excluded_pops=rec['excluded_pops'],torch_version=str(torch.__version__))
    write(run/'config.json',cfg)
    print(tag,flush=True)
    assert list(lt.EXCLUDED_POPS)==rec['excluded_pops']
    f=TimestralForecaster.from_pretrained(weights,device='cuda',local_files_only=True)
    m=f.model.eval().requires_grad_(False)
    versions=[p._version for p in m.parameters()]
    panels={}
    for j,g in enumerate(sexes):
        d=lt.load(sex=g,ages=(20,100),years=(1950,2004))
        for i,c in enumerate(pops):
            x=d[d['pop']==c].pivot(index='age',columns='year',values='mx').to_numpy()
            assert x.shape==(81,55) and (x>0).all() and (x<1).all()
            panels[i,j]=torch.tensor(np.log(x),device='cuda',dtype=torch.double)
    def sample(k):
        i,j,t=k
        n=t-1949
        x=panels[i,j]
        return prepare(f,x[:,:n].float(),i,j,x[:,n:n+15].contiguous())
    def keys(origins):
        return [(i,j,t) for i,j in panels for t in origins]
    train=keys(cfg['train_origins'])
    val=keys([1989])
    data={k:sample(k) for k in train+val}
    def official(k):
        i,j,t=k
        return f.forecast(panels[i,j][:,:t-1949].float().contiguous()[None],prediction_length=15).quantiles[0,...,2:19:2].double()
    refs={k:official(k) for k in [train[0],val[0]]}
    torch.manual_seed(42)
    mod=Adapter(m,case).cuda()
    initial={k:v.clone() for k,v in mod.state_dict().items()}
    engines={n:Engine(f,mod,n) for n in (1,2)}
    def engine(b):return engines[b[0].shape[1]//32]
    for k,r in refs.items():
        with torch.no_grad():
            q=engine(data[k]).forward(data[k])
            print('official parity',k,(q-r).abs().max().item(),flush=True)
            torch.testing.assert_close(q,r,rtol=2e-5,atol=8e-5)
    params=list(mod.parameters())
    for p in params:p.grad=torch.zeros_like(p)
    def reset():
        torch.manual_seed(42)
        mod.load_state_dict(initial)
        return random.Random(42),torch.optim.AdamW(params,lr=initial_lr,weight_decay=.01)
    def validate():
        total=torch.zeros((),device='cuda',dtype=torch.double)
        for k in val:
            total.add_(engine(data[k]).run(data[k],False)[0])
        return total.item()/2
    def step(batch,lr,phase,num):
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=False)
        total=torch.zeros((),device='cuda',dtype=torch.double)
        for k in batch:
            total.add_(engine(data[k]).run(data[k],True)[0])
        grads=torch.stack([p.grad.norm() for p in params])
        assert torch.isfinite(grads).all() and grads.max()>0 and math.isfinite(total.item())
        if num in (1,2,3):
            norms=dict(zip(dict(mod.named_parameters()),grads.tolist()))
            write(logs/f'{phase}_grad_{num}.json',norms)
            if num==2:assert norms['project.weight']>0
        opt.step()
        with (logs/(phase+'_steps.jsonl')).open('a') as h:
            print(json.dumps(dict(step=num,lr=lr,loss=total.item(),batch=batch)),file=h)
    rng,opt=reset()
    start=time.time()
    zero=validate()
    print('zero',zero,flush=True)
    assert math.isfinite(zero)
    history=[dict(epoch=0,loss=zero,step=0)]
    best=float('inf')
    record=zero
    rates=[]
    lr=initial_lr
    stale=0
    for epoch in range(1,21):
        order=rng.sample(train,len(train))
        for ix in range(0,102,17):
            rates.append(lr)
            step(order[ix:ix+17],lr,'validation',len(rates))
        loss=validate()
        assert math.isfinite(loss)
        history.append(dict(epoch=epoch,step=len(rates),loss=loss,lr=lr))
        write(logs/'validation.json',history)
        print(case,epoch,lr,loss,round(time.time()-start,1),flush=True)
        if loss<best:
            best,selected=loss,rates.copy()
            folder=run/'weights/best'
            folder.mkdir(parents=True,exist_ok=True)
            save_file(mod.state_dict(),str(folder/'adapter.safetensors'))
        stale=0 if loss<record else stale+1
        record=min(record,loss)
        if stale>=3:
            if lr==low_lr:break
            lr=low_lr
            stale=0
    plan=dict(step_rates=selected,best_epoch=len(selected)//6,validation_loss=best,refit_origins=cfg['refit_origins'])
    write(logs/'selection.json',plan)
    print(case,'selected',plan,flush=True)
    mod.load_state_dict(load_file(str(folder/'adapter.safetensors')))
    assert abs(validate()-best)<1e-7
    assert versions==[p._version for p in m.parameters()]
    rng,opt=reset()
    assert abs(validate()-zero)<1e-7
    refit=keys(cfg['refit_origins'])
    assert len(refit)==204
    data.update({k:sample(k) for k in refit if k not in data})
    for ix,lr in enumerate(selected):
        if ix%12==0:order=rng.sample(refit,204)
        pos=ix%12*17
        step(order[pos:pos+17],lr,'refit',ix+1)
        if (ix+1)%6==0: print(case,'refit',ix+1,len(selected),flush=True)
    assert versions==[p._version for p in m.parameters()]
    folder=run/'weights/final'
    folder.mkdir(parents=True)
    save_file(mod.state_dict(),str(folder/'adapter.safetensors'))
    write(folder/'config.json',dict(cfg,selection=plan))
    mod.requires_grad_(False).eval()
    forecasts={}
    with torch.no_grad():
        for k in keys([2004]):
            b=sample(k)
            q=engine(b).forward(b)
            # Check all 34 groups against the official forecaster.
            # Official single sign branches have 81 rows, use the matching gates.
            mod.gate=mod.gate[:81]
            torch.testing.assert_close(q,official(k),rtol=2e-5,atol=8e-5)
            forecasts[pops[k[0]],sexes[k[1]]]=q.cpu().numpy()
    out=run/'evaluation/final'/('Timestral_'+case+'_2005_2019')
    out.mkdir(parents=True)
    df=expected_keys().to_frame(index=False)
    arr=np.stack([forecasts[c,g] for c in pops for g in sexes]).reshape(-1,9)
    df['pred_mx']=np.exp(arr[:,4])
    df[SCHEMA['optional_quantiles']]=arr
    df.to_csv(out/'predictions.csv',index=False)
    verify(out)
    write(logs/'completed.json',dict(seconds=time.time()-start,rows=len(df),verified=True))
    print(case,'PASS',out,flush=True)
    for h in mod.handles:h.remove()

if __name__=='__main__':
    import gc
    for case in sys.argv[3:] or ['B_LR1e4']:
        with torch.cuda.stream(torch.cuda.Stream()):
            main('B',.0001) if case=='B_LR1e4' else main(case)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()



