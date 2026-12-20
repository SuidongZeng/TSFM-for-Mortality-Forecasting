import math,sys,random,shutil,time,json
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from safetensors.torch import save_file,load_file
from .ara_io import read,setup,attach,window,joint_loss,pinball_loss,joint_monotone
from .demo_train import panel,sample


def prepare_experiment(cfg,run):
    assert not cfg['test_selected'] and cfg['train_end']==2004 and not cfg['validation']
    assert cfg['train_origins']==list(range(1964,1990,5))
    train,rows=[],[]
    data=panel(cfg,2004)
    for i,p in enumerate(cfg['population_codes']):
        for sex in ('female','male'):
            d=data[p,sex]
            g=int(sex=='female')
            assert list(d.columns)==list(range(1950,2005))
            for t in reversed(cfg['train_origins']):
                x,n=sample(d,t)
                y=np.log(d.loc[:,t+1:t+15].to_numpy())
                assert y.shape==(81,15) and np.isfinite(y).all() and t+15<=2004
                train.append((x,i,g,torch.tensor(y,device='cuda')))
                rows.append(dict(pop=p,sex=sex,origin=t,target_start=t+1,target_end=t+15,imputed=n))

    assert len(train)==204 
    pd.DataFrame(rows).to_csv(run/'logs/windows.csv',index=False)
    return train

def main(run):
    cfg=read(run/'config.json')
    rec=read(run/'run.json')
    assert cfg['excluded_pops']==rec['excluded_pops'] and rec['parent'] is None
    logs=run/'logs'
    for name in ['refit18','ara_io','native_demography','native_core','demo_core','demo_train','demo_audit']:
        shutil.copyfile(Path(__file__).with_name(name+'.py'),logs/(name+'.py'))
    torch.manual_seed(cfg['seed'])
    rng=random.Random(cfg['seed'])
    net,pool=setup(rec['base'],cfg)
    from timesfm3.torch import cpm_revin_refine as cpm
    versions=[p._version for p in net.parameters()]
    train=prepare_experiment(cfg,run)

    pops=cfg['population_codes']
    pop=cfg['train_population']
    groups=[[j for j,row in enumerate(train) if row[1]==i] for i in range(len(pops))]
    steps=12
    assert len(groups)==17 and all(len(g)==steps for g in groups) and set(pops)==set(pop)
    w=[pop[p]/sum(pop.values()) for p in pops]
    assert math.isclose(sum(w),1)

    rates=cfg['step_rates']
    objective={'joint_monotone':joint_monotone,'mape_fraction_plus_log_pinball':joint_loss,'mean_log_pinball':pinball_loss}.get(cfg['loss'])
    assert all(not p.requires_grad for p in net.parameters())
    assert objective is not None or cfg['loss']=='mape_pct'
    assert 0<len(rates)<=120 and all(v in (.001,.0001) for v in rates)
    mods=attach(net,cfg,pool)
    mods.train()
    opt=torch.optim.AdamW(mods.parameters(),lr=rates[0],weight_decay=cfg['weight_decay'])
    history=[]
    net.use_iterative_cpm_revin=False
    for step,lr in enumerate(rates):
        if step%steps==0:
            queues=[rng.sample(g,steps) for g in groups]
        batch=[q[step%steps] for q in queues]
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total=0.
        for i,j in enumerate(batch):
            x,country,g,y=train[j]
            assert i==country
            with window(net,mods,x.size(-1),i,g):
                z=net.decode.__wrapped__(net,x,horizon=15)
            if objective is not None:
                cost=w[i]*objective(z,y)
            else:
                point=z[0].sort(-1).values[...,4].double()
                valid=torch.isfinite(y)
                cost=w[i]*(100*torch.expm1(point[valid]-y[valid]).abs().mean())
            cost.backward()
            total+=cost.item()
        assert math.isfinite(total) and all(torch.isfinite(p.grad).all() for p in mods.parameters())
        opt.step()
        history.append(dict(step=step+1,lr=lr,train_loss=total,window_ids=batch))
        pd.DataFrame(history).to_csv(logs/'steps.csv',index=False)
        print(f'Step {step+1}/{len(rates)} LR {lr} train loss {total:.7f}',flush=True)
    assert [p._version for p in net.parameters()]==versions
    for start in range(0,len(history),steps):
        part=history[start:start+steps]
        assert len(set(j for r in part for j in r['window_ids']))==17*len(part)
    epoch=len(history)/steps
    dest=run/'weights/final'
    save_file(mods.state_dict(),str(dest/'adapter.safetensors'))
    meta=dict(cfg,epoch=epoch,base_sha256=rec['base']['weights_sha256'])
    (dest/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (logs/'selection.json').write_text(json.dumps(dict(epoch=epoch,step=len(history),slot='final',fixed=True)))
    print('Frozen at step',len(history),'windows',len(history)*17)

if __name__=='__main__':
    main(Path(sys.argv[1]))
