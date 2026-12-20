"""Run from project root with chronos2 python -B -m 实验代码.chronos2_front2."""
import json,sys,random,shutil,os,math
from datetime import datetime
from .chronos2 import ROOT,WEIGHTS,HASHES,digest,save
import torch
from torch import nn
import numpy as np
import pandas as pd
from safetensors.torch import save_file,load_file
from 实验数据 import lifetables as lt
from .native_demography import RankCondition,window
from .verify import SCHEMA,expected_keys,verify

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



WEIGHTS=type(WEIGHTS)(os.environ.get('CHRONOS_WEIGHTS',str(WEIGHTS)))
def main():
    import argparse,inspect,hashlib
    parser=argparse.ArgumentParser()
    parser.add_argument('--lr',type=float,choices=[1e-3,1e-4],default=1e-4)
    lr0=parser.parse_args().lr
    suffix='_Cal_LR1e-4' if lr0==1e-4 else ''
    loss_source=inspect.getsource(joint_loss).strip()
    assert 'def joint_loss' in loss_source
    now=datetime.now().astimezone()
    run=ROOT/'实验记录'/f'{now:%Y%m%d_%H%M%S}_Chronos2_Front2_Joint_Refit{suffix}'
    print(run,flush=True)
    run.mkdir()
    logs=run/'logs'
    for p in [logs,run/'temp',run/'weights/best',run/'weights/final']:
        p.mkdir(parents=True)
    for k in ['TMP','TEMP','TMPDIR','HF_HOME','TORCH_HOME','CUDA_CACHE_PATH']:
        os.environ[k]=str(run/'temp')
    os.environ['HF_HUB_OFFLINE']='1'
    from chronos import Chronos2Pipeline
    from importlib.metadata import version
    assert version('chronos-forecasting')=='2.3.2'
    assert all(digest(WEIGHTS/k)==v for k,v in HASHES.items())
    torch.set_num_threads(4)
    read=lambda path:json.loads(path.read_text(encoding='utf8'))
    base=dict(model='amazon/chronos-2',sha256=HASHES)
    save(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='finetune',base=base,
        output_schema='annual_v2',excluded_pops=lt.EXCLUDED_POPS,parent=None,initial_weights=str(WEIGHTS/'model.safetensors')))
    ref=read(ROOT/'实验配置/Front2_Joint_Val15.json')
    cfg={k:ref[k] for k in ['rank','alpha','dropout','seed','condition','population_codes','sex','ages',
        'quantiles','forecast','optimizer','weight_decay','lr','min_lr','epochs','patience','loss','train_population']}
    cfg.update(loss="MAPE + Log Pinball + GroupCal",lr=lr0,min_lr=lr0/10,joint_loss_sha256=hashlib.sha256(loss_source.encode()).hexdigest())
    pops=cfg['population_codes']
    assert all(cfg[k]==SCHEMA[k] for k in ['population_codes','sex','ages','quantiles','forecast'])
    pop=cfg['train_population']
    assert pop==read(ROOT/'实验配置/weights.json')
    w=[pop[p]/sum(pop.values()) for p in pops]
    assert len(w)==17 and math.isclose(sum(w),1)
    targets=['input_patch_embedding.hidden_layer','input_patch_embedding.residual_layer',
             'output_patch_embedding.output_layer']+[
        f'encoder.block.{i}.layer.{j}.self_attention.{q}' for i in range(2) for j in range(2) for q in ['q','v']]
    cfg.update(model='Chronos-2',targets=targets,history_start=1950,validation=[1990,2004],
        train_origins=[1964,1969,1974],refit_origins=list(range(1964,1990,5)),transform='ln(mx)',
        point='sorted q50',batch='one window per country, population weighted',torch=torch.__version__,
        python=sys.executable,chronos=version('chronos-forecasting'),excluded_pops=lt.EXCLUDED_POPS)
    save(run/'config.json',cfg)
    for name in ['chronos2','paper_chronos2_front2','native_demography','verify']:
        shutil.copy2(ROOT/'实验代码'/f'{name}.py',logs)
    data={}
    for i,p in enumerate(pops):
        for s in cfg['sex']:
            df=lt.load(p,s,years=(1950,2004),ages=(20,100))
            x=df.pivot(index='age',columns='year',values='mx').to_numpy()
            assert x.shape==(81,55) and np.isfinite(x).all() and x.min()>0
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
        return z[:,cols,:15].transpose(1,2).unsqueeze(0)
    @torch.no_grad()
    def validation():
        mods.eval()
        by_country=[[] for _ in pops]
        for i,s in data:
            by_country[i].append(joint_loss(predict(i,s,40),data[i,s][:,40:55]))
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
            t=origin-1949
            assert t+15<=(40 if stage=='train' else 55)
            loss=w[i]*joint_loss(predict(i,s,t),data[i,s][:,t:t+15])
            loss.backward()
            total+=loss.item()
        assert math.isfinite(total) and torch.stack([p.grad.isfinite().all() for p in mods.parameters()]).all()
        if step==2:
            norms={k:p.grad.norm().item() for k,p in mods.named_parameters()}
            save(logs/f'{stage}_gradients.json',norms)
            assert min(norms.values())>0
        opt.step()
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
        cost=sum(update('train',len(steps),lr,queues) for _ in range(6))/6
        v=validation()
        assert math.isfinite(v)
        stale=0 if v<min(r['val_loss'] for r in hist) else stale+1
        row=dict(epoch=epoch,step=len(steps),lr=lr,train_loss=cost,val_loss=v,stale=stale)
        hist.append(row)
        if v<best:
            best=v
            rates=[r['lr'] for r in steps]
            save_file(mods.state_dict(),str(run/'weights/best/adapter.safetensors'))
            save(logs/'selection.json',dict(**row,step_rates=rates))
        print(row,flush=True)
        pd.DataFrame(hist).to_csv(logs/'history.csv',index=False)
        save(logs/'steps.json',steps)
        if stale>=cfg['patience']:
            if lr==cfg['min_lr']: break
            lr=cfg['min_lr']
            stale=0
    mods.load_state_dict(load_file(str(run/'weights/best/adapter.safetensors')))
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
    save(logs/'steps.json',steps)
    save_file(mods.state_dict(),str(run/'weights/final/adapter.safetensors'))
    mods.eval()
    with torch.no_grad():
        q=torch.cat([predict(i,s,55).sort(-1).values for i,s in data]).double().cpu().numpy().reshape(-1,9)
    frame=expected_keys().to_frame(index=False)
    frame['pred_mx']=np.exp(q[:,4])
    frame[SCHEMA['optional_quantiles']]=q
    out=run/'evaluation/final/Chronos2_Front2_Joint_2005_2019'
    out.mkdir(parents=True)
    frame.to_csv(out/'predictions.csv',index=False)
    verify(out)
    print('PASS',run.name,len(rates),flush=True)

if __name__=='__main__':
    main()

