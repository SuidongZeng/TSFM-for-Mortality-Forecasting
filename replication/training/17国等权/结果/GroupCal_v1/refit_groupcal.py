import sys,inspect,torch,gc,random,math,json
import pandas as pd,numpy as np
from pathlib import Path
from safetensors.torch import save_file
from datetime import datetime
A=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent/('seed42_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
out.mkdir()
print(out)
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
 run=p/'实验记录'/('20261218_105559_919309_tf_select' if selecting else '20261218_105559_919309_tf')
 cfg=read(run/'config.json');rec=read(run/'run.json')
 assert cfg['seed']==42 and cfg['input']=='native'
 torch.manual_seed(42);rng=random.Random(42)
 net,pool=setup(rec['base'],cfg)
 pops=cfg['population_codes'];pop=cfg['train_population']
 w=[pop[i]/sum(pop.values()) for i in pops]
 if selecting:train,val=prep(cfg,None)
 else:train=full(cfg,None)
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
 if not selecting:cfg.update(step_rates=rates,source_validation='selection.json')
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
 actual=lt.load(years=(2005,2019),ages=(20,100)).set_index(['pop','sex','age','year']).mx
 raw=[];truth=[];hist=panel(cfg,2004)
 with torch.no_grad():
  for i,country in enumerate(pops):
   for sex in ('female','male'):
    x,_=sample(hist[country,sex],2004)
    with window(net,mods,x.size(-1),i,int(sex=='female')):
     raw.append(net.decode(x,horizon=15)[0].double().cpu().numpy())
    idx=pd.MultiIndex.from_product([[country],[sex],range(20,101),range(2005,2020)])
    truth.append(np.log(actual.reindex(idx).values))
 assert np.isfinite(raw).all() and np.isfinite(truth).all()
 from 实验代码.verify import expected_keys,SCHEMA,validate
 arr=np.stack(raw)
 np.save(out/'raw_log_quantiles.npy',arr)
 keys=expected_keys()
 assert pops==SCHEMA['population_codes'] and SCHEMA['sex']==['female','male']
 d=keys.to_frame(index=False)
 q=np.sort(arr.reshape(-1,9),axis=1)
 d['pred_mx']=np.exp(q[:,4])
 d[SCHEMA['optional_quantiles']]=q
 validate(d)
 d.to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig',mode='x')
 print('export',len(d))
rates=go(A);gc.collect();torch.cuda.empty_cache()
go(A,rates)


