from pathlib import Path
exec((Path(__file__).parent/'common.py').read_text(encoding='utf-8-sig'))
"""Run from project root with chronos2 python -B -m 实验代码.chronos2_front2."""
import json,sys,random,shutil,os,math
from datetime import datetime
from 实验代码.chronos2 import ROOT,WEIGHTS,HASHES,digest,save
import torch
from torch import nn
import numpy as np
import pandas as pd
from safetensors.torch import save_file,load_file
from 实验数据 import lifetables as lt
from 实验代码.native_demography import RankCondition,window
from 实验代码.verify import SCHEMA,expected_keys,verify

# Same gated low-rank update and objective as Front2 Joint36.
class Delta(nn.Module):
    def __init__(self, n, m, cfg):
        super().__init__()
        r=cfg['rank']
        self.drop=nn.Dropout(cfg['dropout'])
        self.A=nn.Linear(n,r,bias=False)
        self.B=nn.Linear(r,m,bias=False)
        nn.init.zeros_(self.B.weight)
        self.scale=cfg['alpha']/r

    def forward(self, module, args, output):
        latent=self.A(self.drop(args[0]))
        if hasattr(self,'gate'):
            assert self.gate is not None
            if self.layout=='seq':
                assert latent.ndim==3 and latent.shape[0]==81
                latent=latent*self.gate[:,None,:]
            elif self.layout=='var':
                assert latent.ndim==3 and latent.shape[1]==81
                latent=latent*self.gate[None,:,:]
            else:
                assert latent.ndim==4 and latent.shape[1]==81
                latent=latent*self.gate[None,:,None,:]
        return output+self.scale*self.B(latent)



def joint_loss(z,y):
    pred=z[0].sort(-1).values.double()
    finite=torch.isfinite(y)
    mask=finite
    mape=torch.expm1(pred[...,4][mask]-y[mask]).abs().mean()
    q=torch.arange(1,10,device=z.device,dtype=torch.float64)/10
    u=y[finite][:,None]-pred[finite]
    return mape+torch.maximum(q*u,(q-1)*u).mean()+(torch.sigmoid(-u/.01).mean(0)-q).square().mean()



def main():
    from chronos import Chronos2Pipeline
    torch.set_num_threads(4)
    cfg=json.loads((CODE/'chronos_template.json').read_text(encoding='utf-8-sig'))
    cfg['loss']='MAPE + Log Pinball + GroupCal'
    pops=cfg['population_codes'];targets=cfg['targets']
    assert pops==P and cfg['sex']==sex and cfg['lr']==.0001
    w=np.array(W[end])/sum(W[end])
    cfg['train_origins']=list(range(end-40,end-19,5))
    cfg['refit_origins']=cfg['train_origins']+[end-10]
    cfg.update(train_population=dict(zip(P,W[end])),validation=[end-9,end],forecast=[end+1,end+10],history_start=end-49)
    cfg.pop('joint_loss_sha256',None)
    dump('config.json',cfg)
    dump('base.json',dict(weights=str(WEIGHTS),sha256=HASHES))
    data={}
    for i,p in enumerate(pops):
        for s in cfg['sex']:
            df=lt.load(p,s,years=(end-49,end),ages=(20,100))
            x=df.pivot(index='age',columns='year',values='mx').to_numpy()
            assert x.shape==(81,50) and np.isfinite(x).all() and x.min()>0
            data[i,s]=torch.tensor(np.log(x),device='cuda')
    ids=torch.zeros(81,dtype=torch.long,device='cuda')
    def init():
        nonlocal net,mods,opt,rng,cols,versions
        net=Chronos2Pipeline.from_pretrained(WEIGHTS,device_map='cuda',local_files_only=True).model
        net.eval().requires_grad_(False)
        versions=[p._version for p in net.parameters()]
        cols=[list(net.chronos_config.quantiles).index(q) for q in cfg['quantiles']]
        torch.manual_seed(cfg['seed'])
        rng=random.Random(cfg['seed'])
        mods=nn.ModuleDict()
        for path in targets:
            linear=net.get_submodule(path)
            m=Delta(linear.in_features,linear.out_features,cfg).cuda()
            m.layout='var' if '.layer.1.' in path else 'seq'
            m.gate=None
            mods[path.replace('.','_')]=m
            linear.register_forward_hook(m)
        mods['condition']=RankCondition(cfg).cuda()
        opt=torch.optim.AdamW(mods.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        print('parameters',sum(p.numel() for p in mods.parameters()),flush=True)
    net=mods=opt=rng=cols=versions=None
    def predict(i,s,t):
        x=data[i,s][:,:t].float()
        with window(net,mods,t,i,int(s=='female')):
            z=net(context=x,group_ids=ids,num_output_patches=1).quantile_preds
        return z[:,cols,:10].transpose(1,2).unsqueeze(0)
    @torch.no_grad()
    def validation():
        mods.eval()
        by_country=[[] for _ in pops]
        for i,s in data:
            by_country[i].append(joint_loss(predict(i,s,40),data[i,s][:,40:50]))
        value=sum(weight*torch.stack(g).mean() for weight,g in zip(w,by_country)).item()
        assert math.isfinite(value)
        return value
    def update(stage,step,lr,queues):
        mods.train()
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total=0.
        for i,q in enumerate(queues):
            s,origin=q[step%len(q)]
            t=origin-end+50
            assert t+10<=(40 if stage=='train' else 50)
            loss=w[i]*joint_loss(predict(i,s,t),data[i,s][:,t:t+10])
            loss.backward()
            total+=loss.item()
        assert math.isfinite(total) and torch.stack([p.grad.isfinite().all() for p in mods.parameters()]).all()
        if step==2:
            norms={k:p.grad.norm().item() for k,p in mods.named_parameters()}
            assert min(norms.values())>0
        opt.step()
        event(stage,step+1,lr,total)
        assert versions==[p._version for p in net.parameters()]
        steps.append(dict(stage=stage,step=step+1,lr=lr,loss=total,windows=[q[step%len(q)] for q in queues]))
        return total
    def shuffle(stage):
        pool=[(s,t) for s in cfg['sex'] for t in reversed(cfg[stage+'_origins'])]
        return [rng.sample(pool,len(pool)) for _ in pops]
    init()
    initial=validation()
    print('epoch 0',initial,flush=True)
    hist=[dict(epoch=0,step=0,val_loss=initial)]
    steps=[]
    lr=cfg['lr']
    stale=0
    best=float('inf')
    for epoch in range(1,cfg['epochs']+1):
        queues=shuffle('train')
        cost=sum(update('train',len(steps),lr,queues) for _ in range(10))/10
        v=validation()
        assert math.isfinite(v)
        stale=0 if v<min(r['val_loss'] for r in hist) else stale+1
        row=dict(epoch=epoch,step=len(steps),lr=lr,train_loss=cost,val_loss=v,stale=stale)
        hist.append(row)
        pd.DataFrame(hist).to_csv(run/'history.csv',index=False)
        if v<best:
            best=v
            rates=[r['lr'] for r in steps]
            state={k:v.clone() for k,v in mods.state_dict().items()}
        print(end,len(steps),v,flush=True)
        if stale>=cfg['patience']:
            if lr==cfg['min_lr']: break
            lr=cfg['min_lr']
            stale=0
    dump('selection.json',dict(steps=len(rates),step_rates=rates,best_epoch=len(rates)//10,val_loss=best))
    save_file(state,str(run/'validation.safetensors'))
    mods.load_state_dict(state)
    assert abs(validation()-best)<1e-7
    net=mods=opt=None
    torch.cuda.empty_cache()
    init()
    assert abs(validation()-initial)<1e-7
    for j,rate in enumerate(rates):
        if j%12==0: queues=shuffle('refit')
        update('refit',j,rate,queues)
        if (j+1)%6==0: print('refit',j+1,len(rates),flush=True)
    assert [x['lr'] for x in steps if x['stage']=='refit']==rates
    mods.eval()
    with torch.no_grad():
        q=torch.cat([predict(i,s,50).sort(-1).values for i,s in data]).double().cpu().numpy().reshape(-1,9)
    save_file(mods.state_dict(),str(run/'refit.safetensors'))
    print('selected',end,len(rates))
    q=q.reshape(17,2,81,10,9)
    score('Chronos',end,np.exp(q[...,4]),q)

for end in [1999,2009]:
 setup_run('Chronos-2-GroupCal',end)
 main();gc.collect();torch.cuda.empty_cache()
