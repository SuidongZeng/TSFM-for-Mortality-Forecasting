from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import minimize_scalar
import os
base=Path(__file__).resolve().parent
os.chdir(base.parents[1])
A=Path('2004人口加权')
sys.path.insert(0,str(A.resolve()))
from 实验代码 import perfect
from 实验代码.lc_rh import lc,forecast
from 实验数据 import lifetables as lt
perfect.HMD=Path(sys.argv[1])
D,E=[perfect.counts(k)[0][:,1:] for k in ['Deaths','Exposures']]
P=perfect.POPS;S=perfect.SEX
def obs(start,end):
 idx=pd.MultiIndex.from_product([P,S,range(start,end+1),range(20,101)],names=['pop','sex','year','age'])
 r=lt.load(years=(start,end),ages=(20,100)).set_index(idx.names).reindex(idx)
 return [r[k].values.reshape(17,2,-1,81) for k in ('mx','qx')]
def ar(k):
 def obj(phi,forecast=False):
  m=((1-phi)*k.sum()+phi*(k[0]+k[-1]))/(len(k)*(1-phi)+2*phi)
  if forecast:return m+(k[-1]-m)*phi**np.arange(1,16)
  r=k-m
  s=(1-phi**2)*r[0]**2+((r[1:]-phi*r[:-1])**2).sum()
  return len(k)*np.log(s/len(k))-np.log1p(-phi**2)
 f=minimize_scalar(obj,bounds=(-.999999,.999999),method='bounded')
 assert f.success
 phi=f.x
 m=((1-phi)*k.sum()+phi*(k[0]+k[-1]))/(len(k)*(1-phi)+2*phi)
 return obj(phi,True),float(phi),float(m)
def fit(end):
 mx,q=obs(1950,end)
 n=end-1949
 pars={}
 ans=np.empty((17,2,81,15))
 for j in range(2):
  agg=D[:,j,:n].sum(0)/E[:,j,:n].sum(0)
  _,b,k=lc(np.log(agg))
  pars[S[j]]=dict(B=b.tolist(),K=k.tolist(),drift=float(np.diff(k).mean()),countries={})
  common=k[:,None]*b
  future=(k[-1]+np.arange(1,16)*np.diff(k).mean())[:,None]*b
  for i in range(17):
   l=np.log(mx[i,j]);a=l.mean(0)
   _,bi,ki=lc(l-a-common)
   pred_i,phi,m=ar(ki)
   pars[S[j]]['countries'][P[i]]=dict(a=a.tolist(),b=bi.tolist(),k=ki.tolist(),phi=phi,stationary_mean=m)
   ans[i,j]=np.exp(a+future+pred_i[:,None]*bi).T
 def cbd(start):
  x=np.arange(start,101)
  h=np.stack([np.ones_like(x),x-x.mean()],axis=1)
  beta=logit(q[:,:,:,start-20:])@np.linalg.pinv(h).T
  pred=beta[:,:,[-1],:]+np.diff(beta,axis=2).mean(axis=2,keepdims=True)*np.arange(1,16)[:,None]
  qh=expit(pred@h.T)
  return (qh/(1-.5*qh)).swapaxes(2,3),dict(age_center=float(x.mean()),beta=beta.tolist(),drift=np.diff(beta,axis=2).mean(axis=2).tolist())
 return {'lilee':(ans,pars),'cbd':cbd(20)}

from 实验代码.verify import validate
def dump(path,v):
 with path.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
for end in [1989,2004]:
 idx=pd.MultiIndex.from_product([P,S,range(20,101),range(end+1,end+16)],names=['pop','sex','age','year'])
 for name,(mx,params) in fit(end).items():
  folder=base/name
  if end==1989:
   folder.mkdir()
   dump(folder/'config.json',dict(model=name,ages=[20,100],sex=S,populations=P,train=[1950,1989],validation=[1990,2004],refit=[1950,2004],forecast=[2005,2019],selection='fixed, no tuning',quantiles=[],hmd=str(perfect.HMD),method=('Sex-specific pooled D/E common factor SVD, random walk with drift, residual rank-one SVD and stationary Gaussian AR(1)' if name=='lilee' else 'OLS logit qx on 1 and age-60, bivariate random walk with drift, mx=qx/(1-0.5*qx)')))
  dump(folder/f'fit_{end}.json',params)
  df=idx.to_frame(index=False)
  df['pred_mx']=mx.ravel()
  assert len(df)==41310 and np.all(np.isfinite(mx)&(mx>0))
  if end==2004:validate(df)
  path=folder/'validation.csv' if end==1989 else base.parent/(name+'.csv')
  df.to_csv(path,encoding='utf-8-sig',index=False,mode='x')
  print(path,len(df))

