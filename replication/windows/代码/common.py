import numpy as np,pandas as pd,sys,inspect,json,random,gc,math
from pathlib import Path

CODE=Path(__file__).resolve().parent
J=CODE.parent
A=J.parent/'training/2004人口加权'
sys.path.insert(0,str(A))
P='AUS AUT BEL CAN CHE DNK ESP FIN FRATNP GBR_NP ITA JPN NLD NOR PRT SWE USA'.split()
W={1999:[18812264,7992324,10226419,30401286,7143991,5321799,40386875,5165474,60501986,58682466,56916317,126631000,15812088,4461913,10217828,8857874,279040000],2009:[21691653,8343323,10796493,33630069,7743831,5523095,46362946,5338871,64706436,62276270,59555454,128047000,16530388,4828726,10568247,9298515,306771529]}
sex=['female','male']
idx=pd.MultiIndex.from_product([P,sex,range(20,101),range(1950,2021)],names=['pop','sex','age','year'])
from 实验数据 import lifetables as lt
rawdata=lt.load(years=(1950,2020),ages=(20,100)).set_index(idx.names).loc[idx]
Y=rawdata.mx.to_numpy().reshape(17,2,81,71)
def score(name,end,m,q=None):
 n=end-1949
 y=Y[...,n:n+10]
 m=m[...,:10]
 assert m.shape==y.shape and np.isfinite(m).all() and (m>0).all(),m.shape
 def price(r):
  t=np.arange(10)
  s=np.exp(-np.cumsum(r[:,:,np.arange(0,61,10)[:,None]+t,t],-1))
  b=1.03**(-1.-t)
  return np.concatenate([np.cumsum(s[:,:,4:]*b,-1),np.cumsum(-np.diff(s[:,:,:3],axis=-1,prepend=1)*b,-1)*10000],axis=2)
 cost=((price(m)-price(y))**2).mean((1,3))
 for label,w in [('pop',np.array(W[end])/sum(W[end])),('eq',np.ones(17)/17)]:
  avg=lambda a:w@a.reshape(17,-1).mean(1)
  c=w@cost
  vals=[100*avg(abs(m/y-1)),np.sqrt(avg(np.log(m/y)**2)),np.sqrt(c[:3].mean()),np.sqrt(c[3:].mean())]
  if q is not None:
   q=np.sort(q[...,:10,:],-1)
   u=np.log(y[...,None])-q;tau=np.arange(1,10)/10
   cv=100*w@((u[...,:4]>=0)&(u[...,8:4:-1]<=0)).reshape(17,-1,4).mean(1)
   vals.extend([avg(np.maximum(tau*u,(tau-1)*u)),cv[0],np.abs(cv-[80,60,40,20]).mean()])
  record=dict(zip(['MAPE_pct','Log_RMSE','Annuity_RMSE','TermLife_RMSE','Log_Pinball','C80_pct','ACE_pp'],vals))
  record.update(dict(zip(['C60_pct','C40_pct','C20_pct'],cv[1:])))
  record.update(dict(zip(['A60','A70','A80','L20','L30','L40'],np.sqrt(c))))
  if label=='pop':
   print(end,name,label,*np.round(vals,7),flush=True)
   pd.DataFrame([record]).to_csv(run/'metrics.csv',index=False)
  else:pd.DataFrame([record]).to_csv(run/'equal_rescore.csv',index=False)
 ids=pd.MultiIndex.from_product([P,sex,range(20,101),range(end+1,end+11)],names=['pop','sex','age','year'])
 frame=ids.to_frame(index=False)
 frame['pred_mx']=m.ravel()
 frame[[f'log_q{i}' for i in range(10,100,10)]]=q.reshape(-1,9)
 assert len(frame)==27540 and np.isfinite(q).all()
 np.testing.assert_allclose(m,np.exp(q[...,4]))
 frame.to_csv(run/'predictions.csv',index=False)
 frame.iloc[:,:4].assign(actual_mx=y.ravel()).to_csv(run/'observations.csv',index=False)
 print('COMPLETE',run,flush=True)
from safetensors.torch import save_file
def dump(file,data):
 (run/file).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
def event(stage,step,lr,loss):
 with (run/'steps.csv').open('a',encoding='utf8') as f:
  print(stage,step,lr,loss,file=f,sep=',')
def setup_run(model,end):
 global run
 run=J/'结果'/f'{end+1}-{end+10}'/model
 run.mkdir(parents=True,exist_ok=False)
 (run/'steps.csv').write_text('stage,update,lr,loss\n',encoding='utf8')
 origins=list(range(end-40,end-19,5))
 dump('split.json',dict(train=[end-49,end-10],validation=[end-9,end],test=[end+1,end+10],train_origins=origins,refit_origins=origins+[end-10],population=dict(zip(P,W[end])),seed=42))
 print(model,end,run,flush=True)


