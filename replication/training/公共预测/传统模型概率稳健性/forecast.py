from pathlib import Path
import os,sys,json
import numpy as np,pandas as pd
from scipy.special import ndtri,logit
from scipy.optimize import minimize_scalar
out=Path(__file__).resolve().parent
root=out.parents[1]
A=root/'2004人口加权'
sys.path.insert(0,str(A))
from 实验代码 import perfect
from 实验代码.lc_rh import lc,rh,forecast
from 实验代码 import lc_rh
from scipy.optimize import minimize
def extended_search(*a,**kw):
 kw['options']=dict(kw['options'],maxls=100)
 return minimize(*a,**kw)
lc_rh.minimize=extended_search
from 实验代码.verify import validate,SCHEMA
from 实验数据 import lifetables as lt
P,S=perfect.POPS,perfect.SEX
base=out.parent/'传统模型概率预测'
read=lambda path:json.loads(path.read_text(encoding='utf-8-sig'))
perfect.HMD=Path(read(out.parent/'LiLee_CBD/lilee/config.json')['hmd'])
D,E=[perfect.counts(k)[0][:,1:] for k in ['Deaths','Exposures']]
keys=['pop','sex','year','age']
idx=pd.MultiIndex.from_product([P,S,range(1950,2005),range(20,101)],names=keys)
df=lt.load(years=(1950,2004),ages=(20,100)).set_index(keys).loc[idx]
mx,q=[df[k].to_numpy().reshape(17,2,55,81) for k in ('mx','qx')]
L=np.log(mx)
T=np.arange(1,16)
X=np.arange(20,101)
H=np.stack([np.ones(81),X-60],axis=1)
tau=np.arange(1,10)/10
def logmx(z):return -np.logaddexp(-z,np.log(.5))
def sd(k):return np.std(np.diff(k),ddof=1)
def ar(k):
 def obj(phi,forecast=False):
  m=((1-phi)*k.sum()+phi*(k[0]+k[-1]))/(len(k)*(1-phi)+2*phi)
  if forecast:return m+(k[-1]-m)*phi**np.arange(1,16)
  r=k-m
  s=(1-phi**2)*r[0]**2+((r[1:]-phi*r[:-1])**2).sum()
  return len(k)*np.log(s/len(k))-np.log(1-phi**2)
 f=minimize_scalar(obj,bounds=(-.999999,.999999),method='bounded')
 assert f.success
 return obj(f.x,True)
models=['lc','lilee','rh','cbd']
errors={m:[] for m in models}
for origin in range(1979,1990):
 n=origin-1949
 y=L[:,:,:n]
 pred={m:np.empty((17,2,81,15)) for m in models}
 for j in range(2):
  agg=D[:,j,:n].sum(0)/E[:,j,:n].sum(0)
  _,B,K=lc(np.log(agg))
  for i in range(17):
   a,b,k=lc(y[i,j])
   pred['lc'][i,j]=np.log(forecast(a,b,k,None)[0])
   _,bi,ki=lc(y[i,j]-a-K[:,None]*B)
   pred['lilee'][i,j]=a[:,None]+B[:,None]*(K[-1]+np.diff(K).mean()*T)+bi[:,None]*ar(ki)
   pred['rh'][i,j]=np.log(forecast(*rh(D[i,j,:n],E[i,j,:n])[:4])[0])
   beta=logit(q[i,j,:n])@np.linalg.pinv(H).T
   pred['cbd'][i,j]=logmx(H@(beta[-1]+T[:,None]*np.diff(beta,axis=0).mean(0)).T)
 for m in models:
  errors[m].append(L[:,:,n:n+15].swapaxes(2,3)-pred[m])
 print(origin,flush=True)
for model in models:
 par=read(base/model/'fit_2004.json')
 orig=pd.read_csv(base/model/'predictions.csv',float_precision='round_trip')
 validate(orig)
 center=np.log(orig.pred_mx.values.reshape(17,2,81,15))
 quant={name:np.empty((*center.shape,9)) for name in ['process_exact','drift','drift_resid','rolling']}
 for i,p in enumerate(P):
  for j,s in enumerate(S):
   key=p+'_'+s
   y=L[i,j]
   loc=center[i,j]
   if model in ('lc','rh'):
    r=par[key];k=np.array(r['k']);b=np.array(r['b'])
    fitted=np.array(r['a'])+k[:,None]*b
    v0=(b[:,None]*sd(k))**2*T
    dv=v0*T/54
    if model=='rh':
     g=np.array(r['gamma'])
     fitted+=g[np.arange(55)[:,None]+(100-X)]
     v0=v0+np.maximum(T-(X[:,None]-20),0)*sd(g)**2
   elif model=='lilee':
    c=par[s];r=c['countries'][p]
    B=np.array(c['B']);K=np.array(c['K'])
    b=np.array(r['b']);k=np.array(r['k']);phi=r['phi']
    fitted=np.array(r['a'])+K[:,None]*B+k[:,None]*b
    v0=(B[:,None]*sd(K))**2*T
    dv=v0*T/54
    v0=v0+(b[:,None]*np.std(k[1:]-phi*k[:-1],ddof=1))**2*np.cumsum(phi**(2*(T-1)))
   else:
    beta=np.array(par['beta'][i][j])
    y=logit(q[i,j])
    fitted=beta@H.T
    loc=H@(beta[-1]+T[:,None]*np.diff(beta,axis=0).mean(0)).T
    v0=np.sum((H@np.cov(np.diff(beta,axis=0),rowvar=False))*H,axis=1)[:,None]*T
    dv=v0*T/54
   vr=np.var(y-fitted,axis=0,ddof=1)[:,None]
   for name,v in [('process_exact',v0),('drift',v0+dv),('drift_resid',v0+dv+vr)]:
    z=loc[:,:,None]+np.sqrt(v[:,:,None])*ndtri(tau)
    quant[name][i,j]=logmx(z) if model=='cbd' else z
 err=np.abs(np.stack(errors[model]))
 assert err.shape==(11,17,2,81,15) and np.isfinite(err).all()
 for ix in range(81):
  half=np.quantile(err[:,:,:,max(0,ix-5):ix+6,:],[.2,.4,.6,.8],axis=(0,3)).transpose(1,2,3,0)
  mid=center[:,:,ix,:,None]
  quant['rolling'][:,:,ix]=np.concatenate([mid-half[...,::-1],mid,mid+half],axis=-1)
 for name,z in quant.items():
  f=out/name
  f.mkdir(exist_ok=True)
  d=orig.copy()
  np.testing.assert_allclose(z[...,4],center,atol=1e-10,rtol=0)
  d[SCHEMA['optional_quantiles']]=z.reshape(-1,9)
  validate(d)
  d.to_csv(f/(model+'.csv'),index=False,encoding='utf-8-sig',mode='x')
 print(model,'PASS',flush=True)

