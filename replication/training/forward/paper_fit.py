import sys,inspect,torch,gc,random,math,json
import pandas as pd,numpy as np
from pathlib import Path
from safetensors.torch import save_file
from datetime import datetime
out=Path(__file__).resolve().parent/('new_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir()
A=out.parents[1]/'2004人口加权'
src=A/'结果/GroupCal_v1/seed42_20261218_154852'
def savejson(name,obj):
 (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
sys.path.insert(0,str(A.resolve()))
from 实验代码 import ara_io as ar, refit18 as rf,demo_train as dt
from 实验代码.ara_io import read,setup,attach,window
from 实验代码.demo_train import panel,sample
from 实验数据 import lifetables as lt
def pure(f):
 s=inspect.getsource(f)
 s='\n'.join(line for line in s.splitlines() if '.to_csv(' not in line)
 ns=dict(f.__globals__)
 exec(s,ns)
 return ns[f.__name__]
prep=pure(dt.prepare);full=pure(rf.prepare_experiment)
def components(z,y):
 pred=z[0].sort(-1).values.double()
 mask=torch.isfinite(y)
 mae=torch.expm1(pred[...,4][mask]-y[mask]).abs().mean()
 q=torch.arange(1,10,device=z.device,dtype=torch.float64)/10
 u=y[mask][:,None]-pred[mask]
 return mae,torch.maximum(q*u,(q-1)*u).mean(),ar.monotone_loss(z,y),(torch.sigmoid(-u/0.01).mean(0)-q).square().mean()
def objective(z,y):
 a,b,c,d=components(z,y)
 return a+b+c+d
def prices(mx):
 j=np.arange(15)
 a=mx.reshape(17,2,81,15)
 s=np.exp(-np.cumsum(a[:,:,np.arange(0,61,10)[:,None]+j,j],axis=-1))
 v=1.03**(-1.-j)
 return np.concatenate([np.cumsum(s[:,:,4:]*v,-1),np.cumsum(-np.diff(s[:,:,:3],axis=-1,prepend=1)*v,-1)*10000],axis=2)
def go(p,rates=None):
 selecting=rates is None
 run=p/'实验记录'/('20261218_105008_204963_tf_select' if selecting else '20261218_105008_204963_tf')
 cfg=read(run/'config.json');rec=read(run/'run.json')
 assert cfg['seed']==42 and cfg['input']=='native'
 torch.manual_seed(42);rng=random.Random(42)
 rec['base']['runtime']=__import__('os').environ.get('TIMESFM_RUNTIME',rec['base']['runtime'])
 net,pool=setup(rec['base'],cfg)
 pops=cfg['population_codes'];pop=cfg['train_population']
 w=[pop[i]/sum(pop.values()) for i in pops]
 cfg.update(train_end=2019,train_origins=list(range(1964,2005,5)),context=[1950,2019],forecast=[2020,2034],protocol='GroupCal_forward',source_validation=str(src/'selection.json'))
 hist=panel(cfg,2019);train=[]
 for i,country in enumerate(pops):
  for sex in ['female','male']:
   data=hist[country,sex]
   for t in reversed(cfg['train_origins']):
    x,_=sample(data,t)
    y=torch.tensor(np.log(data.loc[:,t+1:t+15].to_numpy()),device='cuda')
    assert torch.isfinite(y).all()
    train.append((x,i,int(sex=='female'),y))
 assert len(train)==306
 steps=len(train)//17
 groups=[[j for j,row in enumerate(train) if row[1]==i] for i in range(17)]
 assert all(len(g)==steps for g in groups)
 if selecting:net.decode(train[0][0],horizon=15)
 mods=attach(net,cfg,pool)
 lr=cfg['lr'] if selecting else rates[0]
 opt=torch.optim.AdamW(mods.parameters(),lr=lr,weight_decay=cfg['weight_decay'])
 refine=net.use_iterative_cpm_revin
 @torch.no_grad()
 def validate():
  net.use_iterative_cpm_revin=refine
  mods.eval();by=[[] for _ in pops];qv=[];yv=[]
  for x,i,g,y in val:
   with window(net,mods,x.size(-1),i,g):
    z=net.decode(x,horizon=15)
    by[i].append(objective(z,y));qv.append(z[0].double().cpu().numpy());yv.append(y.cpu().numpy())
  return sum(ww*torch.stack(a).mean() for ww,a in zip(w,by)).item(),np.stack(qv),np.stack(yv)
 if selecting:
  record=validate()[0];best=float('inf');history=[];stale=0
 cfg.update(loss='MAPE + Log Pinball + Mono + GroupCal',epsilon=.01,coefficients=[1,1,1,1],selection='Minimum validation combined loss on trained epochs')
 if not selecting:cfg.update(step_rates=rates,source_validation=str(src/'selection.json'))
 savejson('validation_config.json' if selecting else 'config.json',cfg)
 savejson('base.json',rec['base'])
 epochs=[];trace=[]
 for step in range(steps*cfg['epochs'] if selecting else len(rates)):
  if step%steps==0:queues=[rng.sample(g,steps) for g in groups]
  if not selecting:lr=rates[step]
  opt.param_groups[0]['lr']=lr
  net.use_iterative_cpm_revin=False
  mods.train();opt.zero_grad(set_to_none=True)
  total=0.
  for i,queue in enumerate(queues):
   x,ci,g,y=train[queue[step%steps]]
   with window(net,mods,x.size(-1),ci,g):
    z=net.decode.__wrapped__(net,x,horizon=15)
   cost=w[i]*objective(z,y)
   cost.backward()
   total+=cost.item()
  trace.append([step+1,lr,total])
  assert all(torch.isfinite(t.grad).all() for t in mods.parameters())
  opt.step()
  if step%6==5:print(step+1,total,flush=True)
  if selecting:
   history.append(lr)
   if (step+1)%steps:continue
   v,qs,ys=validate()
   epochs.append([step+1,lr,v])
   print('validation',step+1,lr,v)
   if v<best:
    state={k:t.detach().cpu().clone() for k,t in mods.state_dict().items()}
    best=v;chosen=history.copy();vbest=100*np.mean((ys>=qs.min(-1))&(ys<=qs.max(-1)),axis=(1,2)).reshape(17,2).mean(1)@np.array(w)
   stale=0 if v<record else stale+1;record=min(record,v)
   if stale>=cfg['patience']:
    if lr==cfg['min_lr']:break
    lr=cfg['min_lr'];stale=0
 if selecting:
  pd.DataFrame(epochs,columns=['steps','lr','validation_loss']).to_csv(out/'validation.csv',index=False)
  save_file(state,str(out/'validation_adapter.safetensors'))
  savejson('selection.json',dict(steps=len(chosen),val_loss=best,coverage80=vbest,step_rates=chosen))
  print(p,'CAL1 best steps',len(chosen),'val',best,'val coverage',vbest,flush=True)
  return chosen
 save_file(mods.state_dict(),str(out/'adapter.safetensors'))
 pd.DataFrame(trace,columns=['step','lr','loss']).to_csv(out/'refit.csv',index=False)
 net.use_iterative_cpm_revin=refine
 mods.eval()
 raw=[]
 with torch.no_grad():
  for i,country in enumerate(pops):
   for sex in ('female','male'):
    x,_=sample(hist[country,sex],2019)
    with window(net,mods,x.size(-1),i,int(sex=='female')):
     raw.append(net.decode(x,horizon=15)[0].double().cpu().numpy())
 arr=np.stack(raw)
 assert np.isfinite(arr).all()
 np.save(out/'raw_log_quantiles.npy',arr)
 d=pd.MultiIndex.from_product([pops,['female','male'],range(20,101),range(2020,2035)],names=['pop','sex','age','year']).to_frame(index=False)
 q=np.sort(arr.reshape(-1,9),axis=1)
 d['pred_mx']=np.exp(q[:,4])
 d[[f'log_q{i}' for i in range(10,100,10)]]=q
 d.to_csv(out/'predictions.csv',index=False,mode='x')
 print('export',len(d))
go(A,read(src/'selection.json')['step_rates'])
