import sys,random,time,shutil,math,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file,load_file
from 实验数据 import lifetables as lt
from .demo_core import load,call,create_supplement

def panel(cfg,last):
    df=lt.load(years=(1950,last),ages=(20,100))
    df=df[df.sex.isin(['female','male'])]
    codes=cfg['population_codes']
    assert not set(codes)&set(cfg['excluded_pops'])
    return {(p,g):d.pivot(index='age',columns='year',values='mx').reindex(
        index=range(20,101),columns=range(int(d.year.min()),last+1))
        for (p,g),d in df.groupby(['pop','sex']) if p in codes}

def sample(d,T):
    hist=d.loc[:,:T]
    logs=np.log(hist.where(hist>0))
    x=logs.interpolate(axis=1,limit_direction='both').to_numpy()
    assert np.isfinite(x).all() and hist.columns[-1]==T
    return torch.as_tensor(x[None],device='cuda',dtype=torch.float32), int(logs.isna().sum().sum())

def prepare(cfg,run):
    start_val,end_val=cfg['validation_period']
    cutoff=start_val-1
    assert cfg.get('train_end',cutoff)==cutoff and end_val==2004 and start_val in (1990,2000) and cfg['forecast']==[2005,2019]
    assert cfg['validation']==cfg['population_codes']==cfg['test_pops']
    data=panel(cfg,2004)
    train,val,rows=[],[],[]
    held=set(cfg['validation'])
    assert len(data)==2*len(cfg['population_codes']) and len(held)==len(cfg['validation']) and held<=set(cfg['population_codes'])
    for (p,g),d in data.items():
        start=int(d.columns[0])
        for T in range(cutoff,start+cfg['min_context']-2,-cfg['stride']):
            is_val=p in held and T==cutoff
            if p in held and not is_val and T+15>cutoff:
                continue
            h=end_val-cutoff if is_val else 15
            assert T+h<=2004 and (is_val or p not in held or T+h<=cutoff)
            x,n=sample(d,T)
            truth=d.loc[:,T+1:T+h]
            y=np.log(truth.where(truth>0)).to_numpy()
            assert x.shape[-1]>=15 and y.shape==(81,h)
            row=(x,cfg['population_codes'].index(p),int(g=='female'),torch.tensor(y,device='cuda'))
            (val if is_val else train).append(row)
            rows.append(dict(pop=p,sex=g,history_start=start,origin=T,target_start=T+1,
                             target_end=T+h,split='validation' if is_val else 'train',imputed=n))
    df=pd.DataFrame(rows)
    assert len(val)==2*len(held) and set(df[df.split=='train']['pop'])==set(cfg['population_codes'])
    df.to_csv(run/'logs/windows.csv',index=False)
    print('windows',len(train),len(val))
    return train,val

def score(z,y):
    q=z[0].sort(-1).values[...,4].double()
    valid=torch.isfinite(y)&(y!=0)
    return 100*((q[valid]-y[valid])/y[valid]).abs()

@torch.no_grad()
def validate(net,m,val):
    preds=[]; losses=[]
    for x,r,g,y in val:
        z=call(net,m,x,r,g)
        losses.append(score(z,y))
        preds.append(z[0].cpu().numpy())
    result=torch.cat(losses).mean().item()
    assert math.isfinite(result)
    return result,np.stack(preds)

def fit(run,net):
    cfg=json.loads((run/'config.json').read_text())
    record=json.loads((run/'run.json').read_text(encoding='utf8'))
    assert cfg['excluded_pops']==record['excluded_pops']
    torch.manual_seed(cfg['seed'])
    rng=random.Random(cfg['seed'])
    vocab,m=create_supplement(cfg['population_codes'],'cuda',cfg['seed'])
    opt=torch.optim.Adam(m.parameters(),lr=cfg['lr'])
    assert vocab==cfg['population_codes'] and list(dict(m.named_parameters()))==cfg['trainable']
    assert all(not p.requires_grad for p in net.parameters())
    versions=[p._version for p in net.parameters()]
    train,val=prepare(cfg,run)
    for file in ['demo_train.py','demo_core.py','demographic.py','demo_init.py']:
        shutil.copyfile(Path(__file__).with_name(file),run/'logs'/file)
    x,r,g,y=train[0]
    with torch.no_grad():
        m.scale=0
        assert torch.equal(net.decode(x,horizon=15),call(net,m,x,r,g))
        m.scale=cfg['scale']
        ref=call(net,m,x,r,g)
    assert torch.equal(ref,call(net,m,x,r,g).detach())
    def save(slot):
        dest=run/'weights'/slot
        save_file(m.state_dict(),dest/'module.safetensors')
        desc=dict(vocab=vocab,scale=m.scale,step=step,base_sha256=record['base']['weights_sha256'],
                  trainable=cfg['trainable'],seed=cfg['seed'])
        (dest/'config.json').write_text(json.dumps(desc,indent=2))
    step=0
    m.scale=0
    base,_=validate(net,m,val)
    m.scale=cfg['scale']
    initial,_=validate(net,m,val)
    print(run.name,'base',base,'initial',initial,'params',sum(p.numel() for p in m.parameters()))
    best=float('inf'); stale=0; reduced=False; history=[]; queue=[]; scores=[]
    t=time.time()
    latest=run/'checkpoints/latest.pt'
    if latest.exists():
        state=torch.load(latest,weights_only=False)
        m.load_state_dict(state['m']); opt.load_state_dict(state['opt'])
        rng.setstate(state['rng'])
        step,best,stale,reduced,history,queue=state['progress']
        if history[-1]['event']=='stop':
            return
    while True:
        if not queue:
            queue=list(range(len(train)))
            rng.shuffle(queue)
        x,r,g,y=train[queue.pop()]
        opt.zero_grad(set_to_none=True)
        loss=score(call(net,m,x,r,g),y).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        if step==0:
            print('grad norms',[p.grad.norm().item() for p in m.parameters()])
        opt.step()
        step+=1
        scores.append(loss.item())
        if step%16==0:
            print('step',step,'seconds',round(time.time()-t,1),'train',np.mean(scores))
        if step%cfg['validation_interval']:
            continue
        metric,preds=validate(net,m,val)
        lr=opt.param_groups[0]['lr']
        event='wait'
        if metric<best:
            best=metric; stale=0; event='best'
            save('best')
            np.save(run/'logs/validation_best.npy',preds)
        else:
            stale+=1
            if stale>=cfg['patience']:
                if reduced:
                    event='stop'
                else:
                    opt.param_groups[0]['lr']*=cfg['lr_factor']
                    stale=0; reduced=True; event='reduce'
        history.append(dict(step=step,lr=lr,train_mape=np.mean(scores),val_mape=metric,
                            base=base,initial=initial,best=best,event=event))
        scores=[]
        print(history[-1])
        pd.DataFrame(history).to_csv(run/'logs/history.csv',index=False)
        assert versions==[p._version for p in net.parameters()] and all(p.grad is None for p in net.parameters())
        if event=='stop':
            save('final')
        torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),rng=rng.getstate(),
                        progress=(step,best,stale,reduced,history,queue)),latest.with_suffix('.tmp'))
        latest.with_suffix('.tmp').replace(latest)
        if event=='stop':
            break
    print('FROZEN PASS',run.name,best)

if __name__=='__main__':
    runs=list(map(Path,json.loads(Path(sys.argv[1]).read_text())))
    net=load(json.loads((runs[0]/'run.json').read_text(encoding='utf8'))['base'])
    for run in runs:
        fit(run,net)
