"""Frozen ARA with input and selected-output LoRA. Run from the project root."""
import json, math, random, shutil, sys, time
from pathlib import Path
import torch
from torch import nn
import pandas as pd
from safetensors.torch import save_file, load_file
from .demo_train import prepare
from .demo_core import load as load_base
from .demo_audit import audit
from .native_demography import Demography,RankCondition,LayerCondition,Covariates,window


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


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


class BlockCompression(nn.Module):
    """Two independent convex 32-to-1 projections shared across quantiles."""
    def __init__(self):
        super().__init__()
        self.logits=nn.Parameter(torch.zeros(2,32))

    def forward(self,module,args,output):
        blocks=output.unflatten(-1,(2,32,9))
        weights=self.logits.softmax(-1).to(blocks.dtype)
        return (blocks*weights.unsqueeze(-1)).sum(-2).flatten(-2)


def setup(base,cfg):
    if cfg['input']=='native':
        from .native_core import load
        return load(base),None
    pool=BlockCompression().cuda() if cfg.get('compression')=='softmax_2x32' else None
    net=load_base(base,output_hook=pool)
    return net,pool


def attach(net,cfg,pool=None):
    layers=net.pre_transformer_resblock
    mods=nn.ModuleDict()
    for name,layer,size in [('hidden',layers.hidden_layer,1280),
                            ('residual',layers.residual_layer,1280),('head',net.output_head,576 if cfg['input']=='native' else 18)]:
        if name=="head" and pool is not None:
            mods["pool"]=pool
            continue
        mods[name]=Delta(layer.in_features,size,cfg).cuda()
        layer.register_forward_hook(mods[name])
    expected=4800*cfg["rank"] if cfg['input']=='native' else (11840 if pool is not None else 16968)
    if cfg.get('full_linear'):
        actual={n for n,m in net.named_modules() if isinstance(m,nn.Linear)}
        assert actual==set(cfg['targets']) and len(actual)==204
    for path in cfg.get('attention_targets',[])+cfg.get('other_targets',[]):
        linear=net.get_submodule(path)
        name=path.replace('.','_')
        if name in mods:
            raise ValueError(path)
        mods[name]=Delta(linear.in_features,linear.out_features,cfg).cuda()
        linear.register_forward_hook(mods[name])
        expected+=cfg['rank']*(linear.in_features+linear.out_features)
    if 'condition' in cfg:
        assert cfg['input']=='native' and 'demography' not in cfg and len(mods)==3+len(cfg['attention_targets'])
        split=cfg['condition'].get('mode')=='country_then_sex'
        for name,m in mods.items():
            if split:
                if not name.startswith('transformer_stack_layers_'):
                    continue
                m.condition_layer=int(name.split('_')[3])
            m.layout='seq' if 'seq_attn' in name else 'var' if 'var_attn' in name else 'io'
            m.gate=None
        mods['condition']=(LayerCondition if split else RankCondition)(cfg).cuda()
        c=cfg['condition']
        expected+=len(cfg['population_codes'])*c['country']+2*c['sex']
        if not split:
            expected+=(c['age_spline']+c['country']+c['sex']+1)*cfg['rank']
    if 'demography' in cfg:
        assert cfg['input']=='native'
        mods['demography']=Demography(cfg).cuda()
        expected+=396080
    if 'covariates' in cfg:
        mods['covariates']=Covariates(cfg).cuda()
        expected+=1280 if cfg['covariates']['mode']=='SharedPrompt' else 144+25*(2560 if cfg['covariates']['mode']=='FiLM' else 1280)
    assert sum(p.numel() for p in mods.parameters())==expected
    return mods


def pinball_loss(z,y):
    pred=z[0].sort(-1).values.double()
    finite=torch.isfinite(y)
    q=torch.arange(1,10,device=z.device,dtype=torch.float64)/10
    u=y[finite][:,None]-pred[finite]
    return torch.maximum(q*u,(q-1)*u).mean()


def joint_loss(z,y):
    pred=z[0].sort(-1).values.double()
    finite=torch.isfinite(y)
    mask=finite
    mape=torch.expm1(pred[...,4][mask]-y[mask]).abs().mean()
    q=torch.arange(1,10,device=z.device,dtype=torch.float64)/10
    u=y[finite][:,None]-pred[finite]
    return mape+torch.maximum(q*u,(q-1)*u).mean()


def monotone_loss(z,y):
    raw=z[0][torch.isfinite(y)].double()
    return (raw[:,:-1]-raw[:,1:]).clamp_min(0).sum(-1).mean()


def joint_monotone(z,y):
    return joint_loss(z,y)+monotone_loss(z,y)


def main(run):
    cfg=read(run/'config.json')
    rec=read(run/'run.json')
    assert cfg['excluded_pops']==rec['excluded_pops'] and rec['parent'] is None
    logs=run/'logs'
    for name in ['ara_io','native_demography','native_core','demo_core','demo_train','demo_audit']:
        shutil.copyfile(Path(__file__).with_name(name+'.py'),logs/(name+'.py'))
    torch.manual_seed(cfg['seed'])
    rng=random.Random(cfg['seed'])
    net,pool=setup(rec['base'],cfg)
    from timesfm3.torch import cpm_revin_refine as cpm
    versions=[p._version for p in net.parameters()]
    train,val=prepare(cfg,run)
    audit(run)
    pops=cfg['population_codes']
    pop=cfg['train_population']
    groups=[[j for j,row in enumerate(train) if row[1]==i] for i in range(len(pops))]
    steps=10 if cfg["validation_period"]==[2000,2004] else 6
    assert len(groups)==17 and all(len(g)==steps for g in groups) and set(pops)==set(pop)
    w=[pop[p]/sum(pop.values()) for p in pops]
    assert math.isclose(sum(w),1) and len(val)==34
    assert cfg['lr']==1e-3 and cfg['min_lr']==1e-4
    assert cfg['epochs']<=20 and cfg['patience']==3 and cfg['loss'] in ('mape_pct','mape_fraction_plus_log_pinball','mean_log_pinball','joint_monotone')
    def loss(z,y):
        if cfg['loss']=='joint_monotone':
            return joint_monotone(z,y)
        if cfg["loss"]=="mean_log_pinball":
            return pinball_loss(z,y)
        if cfg['loss']=='mape_fraction_plus_log_pinball':
            return joint_loss(z,y)
        point=z[0].sort(-1).values[...,4].double()
        valid=torch.isfinite(y)
        return 100*torch.expm1(point[valid]-y[valid]).abs().mean()
    x=train[0][0]
    ref=net.decode(x,horizon=15)
    mods=attach(net,cfg,pool)
    opt=torch.optim.AdamW(mods.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    mods.eval()
    with window(net,mods,x.size(-1),train[0][1],train[0][2]):
        if cfg.get('covariates',{}).get('mode') in ('Prompt','SharedPrompt'):
            ref=net.decode(x,horizon=15)
            assert torch.isfinite(ref).all()
        else:
            assert torch.equal(ref,net.decode(x,horizon=15))
    assert not any(p.requires_grad for p in net.parameters())
    print('LoRA zero delta verified, trainable params',sum(p.numel() for p in mods.parameters()))
    @torch.no_grad()
    def validate():
        mods.eval()
        by_country=[[] for _ in pops]
        for x,i,g,y in val:
            with window(net,mods,x.size(-1),i,g):
                by_country[i].append(loss(net.decode(x,horizon=y.shape[-1]),y))
        assert all(len(g)==2 for g in by_country)
        value=sum(weight*torch.stack(g).mean() for weight,g in zip(w,by_country)).item()
        assert math.isfinite(value)
        return value
    def save(slot,epoch):
        dest=run/'weights'/slot
        save_file(mods.state_dict(),str(dest/'adapter.safetensors'))
        meta=dict(cfg,epoch=epoch,base_sha256=rec['base']['weights_sha256'])
        (dest/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    ck=run/'checkpoints/latest.pt'
    if ck.exists():
        s=torch.load(ck,weights_only=False)
        mods.load_state_dict(s['adapter'])
        opt.load_state_dict(s['optimizer'])
        rng.setstate(s['rng'])
        torch.cuda.set_rng_state(s['cuda'])
        history=s['history']
    else:
        history=[dict(epoch=0,step=0,val_loss=validate(),stale=0)]
    print('start',history[-1])
    original=cpm.cpm_iterative_revin_refine
    native=cfg['input']=='native'
    refine=net.use_iterative_cpm_revin
    if native:
        # Only the observed token supplies this 15-year horizon.
        try:
            net.use_iterative_cpm_revin=False
            with window(net,mods,x.size(-1),train[0][1],train[0][2]):
                torch.testing.assert_close(net.decode(x,horizon=15),ref,rtol=0,atol=0)
        finally:
            net.use_iterative_cpm_revin=refine
    for epoch in range(len(history),cfg['epochs']+1):
        start=time.time()
        queues=[rng.sample(g,steps) for g in groups]
        mods.train()
        total=0.
        for k,batch in enumerate(zip(*queues)):
            step_loss=0.
            opt.zero_grad(set_to_none=True)
            if native:
                net.use_iterative_cpm_revin=False
            else:
                cpm.cpm_iterative_revin_refine=net.annual_refine
            try:
                for i,j in enumerate(batch):
                    x,country,g,y=train[j]
                    assert country==i
                    with window(net,mods,x.size(-1),country,g):
                        z=net.decode.__wrapped__(net,x,horizon=15)
                    cost=w[i]*loss(z,y)
                    cost.backward()
                    step_loss+=cost.item()
            finally:
                net.use_iterative_cpm_revin=refine
                cpm.cpm_iterative_revin_refine=original
            grads={n:p.grad.norm().item() for n,p in mods.named_parameters()}
            assert all(math.isfinite(g) for g in grads.values())
            if epoch==1 and k==0:
                print('First gradient check passed',len(grads),'tensors')
                # A single observed patch has no temporal Q/K competition.
                assert all(grads[n+'.B.weight']>0 for n in mods if n not in ('pool','demography','condition','covariates')
                           and not n.endswith(('seq_attn_query_proj','seq_attn_key_proj')))
                (logs/'first_gradients.json').write_text(json.dumps(grads,indent=2))
                if pool is not None:
                    assert (pool.logits.grad.norm(dim=1)>0).all()
            if epoch==1 and k in (0,1) and 'demography' in mods:
                assert grads['demography.project.weight']>0
                if k==1:
                    assert min(grads['demography.'+n+'.weight'] for n in ('country','sex'))>0
                    print('Demographic projection, country and sex gradients verified')
            if 'condition' in mods and epoch==1 and k==2:
                checks={n:g for n,g in grads.items() if n.startswith('condition.')}
                assert min(checks.values())>0
                print('Conditional gradients',checks)
            opt.step()
            total+=step_loss
            print(f"Epoch {epoch}/{cfg['epochs']} Step {k+1}/{steps} LR {opt.param_groups[0]['lr']:.6g} {cfg['loss']} {step_loss:.7f}",flush=True)
        assert [p._version for p in net.parameters()]==versions
        value=validate()
        better=epoch==1 or value<min(row['val_loss'] for row in history[1:])
        if better:
            save('best',epoch)
        stale=0 if value<min(row['val_loss'] for row in history) else history[-1]['stale']+1
        lr=opt.param_groups[0]['lr']
        if stale>=cfg['patience'] and epoch<cfg['epochs'] and lr>cfg['min_lr']:
            for group in opt.param_groups:
                group['lr']=cfg['min_lr']
            stale=0
            print('LR',lr,'->',opt.param_groups[0]['lr'],flush=True)
        history.append(dict(epoch=epoch,step=epoch*steps,train_loss=total/steps,val_loss=value,
                            lr=lr,next_lr=opt.param_groups[0]['lr'],stale=stale,seconds=time.time()-start))
        pd.DataFrame(history).to_csv(logs/'history.csv',index=False)
        print(history[-1],flush=True)
        torch.save(dict(adapter=mods.state_dict(),optimizer=opt.state_dict(),history=history,
                        cuda=torch.cuda.get_rng_state(),rng=rng.getstate(),queues=queues),ck.with_suffix('.tmp'))
        ck.with_suffix('.tmp').replace(ck)
        if lr==cfg['min_lr'] and stale>=cfg['patience']:
            print('Early stop',epoch,flush=True)
            break
    save('final',history[-1]['epoch'])
    best=min(history[1:],key=lambda r:r['val_loss'])
    mods.load_state_dict(load_file(str(run/'weights/best/adapter.safetensors')))
    assert abs(validate()-best['val_loss'])<1e-8
    print('verified best',best)
    (logs/'selection.json').write_text(json.dumps(best,indent=2))


if __name__=='__main__':
    raise SystemExit('ARA 已停用。原生 LoRA 请使用 python -m 实验代码.native_lora')
