from pathlib import Path
import sys,json,shutil
import numpy as np,pandas as pd
from scipy.special import ndtri
out=Path(__file__).resolve().parent
root=out.parents[1]
A=root/'2004人口加权'
sys.path.insert(0,str(A))
from 实验代码.verify import validate,expected_keys,SCHEMA
read=lambda path:json.loads(path.read_text(encoding='utf-8-sig'))
P,S=SCHEMA['population_codes'],SCHEMA['sex']
K=expected_keys()
T=np.arange(1,16)
X=np.arange(20,101)
tau=np.arange(1,10)/10
seed=20261215
N=10000
def rw(rng,s):
 return np.cumsum(rng.standard_normal((N,15))*s,axis=1)
def sd(a):
 return np.std(np.diff(a),ddof=1)
def logmx(eta):
 return -np.logaddexp(-eta,np.log(.5))
for model,stream in zip(['lc','rh','lilee','cbd'],np.random.SeedSequence(seed).spawn(4)):
 rng=np.random.default_rng(stream)
 folder=out/model
 folder.mkdir()
 src=out.parent/'LiLee_CBD'/model/'fit_2004.json' if model in ('lilee','cbd') else Path(sys.argv[1])/read(A/'04_backtest/runs.json')[model]['run']/'logs/fit_2004.json'
 shutil.copyfile(src,folder/'fit_2004.json')
 par=read(src)
 df=pd.read_csv(out.parent/(model+'.csv'),float_precision='round_trip')
 validate(df)
 df=df.set_index(K.names).loc[K].reset_index()
 eta0=np.log(df.pred_mx.values.reshape(17,2,81,15))
 quant=np.empty((17,2,81,15,9))
 scales={};check=[]
 if model=='lilee':
  shared={s:rw(rng,sd(par[s]['K'])) for s in S}
 for i,p in enumerate(P):
  for j,s in enumerate(S):
   key=p+'_'+s
   if model in ['lc','rh']:
    r=par[key];b=np.array(r['b']);k=np.array(r['k'])
    mu=np.array(r['a'])[:,None]+b[:,None]*(k[-1]+r['drift']*T)
    sig=sd(k)
    v=b[:,None]**2*T*sig**2
    paths=mu[:,:,None]+b[:,None,None]*rw(rng,sig).T
    scales[key]=dict(period_sd=sig)
    if model=='rh':
     g=np.array(r['gamma'])
     idx=len(k)+T[None,:]-1+(100-X)[:,None]
     mu_g=g[np.minimum(idx,len(g)-1)]
     nnew=np.maximum(idx-len(g)+1,0)
     assert nnew.max()==15
     sg=sd(g)
     mu+=mu_g
     v+=nnew*sg**2
     paths+=mu_g[:,:,None]
     innov=np.vstack([np.zeros(N),rw(rng,sg).T])
     paths[nnew>0]+=innov[nnew[nnew>0]]
     scales[key]['new_cohort_sd']=sg
   elif model=='lilee':
    common=par[s];r=common['countries'][p]
    B=np.array(common['B']);b=np.array(r['b']);k=np.array(r['k'])
    phi=r['phi'];m=r['stationary_mean']
    mu=np.array(r['a'])[:,None]+B[:,None]*(common['K'][-1]+common['drift']*T)+b[:,None]*(m+(k[-1]-m)*phi**T)
    sig=np.std(k[1:]-phi*k[:-1],ddof=1)
    eps=rng.standard_normal((N,15))*sig
    for t in range(1,15):eps[:,t]+=phi*eps[:,t-1]
    paths=mu[:,:,None]+B[:,None,None]*shared[s].T+b[:,None,None]*eps.T
    v=B[:,None]**2*T*sd(common['K'])**2+b[:,None]**2*sig**2*np.cumsum(phi**(2*(T-1)))
    scales[key]=dict(common_sd=sd(common['K']),specific_sd=sig)
   else:
    beta=np.array(par['beta'][i][j]);h=np.column_stack([np.ones(81),X-par['age_center']])
    cov=np.cov(np.diff(beta,axis=0),rowvar=False,ddof=1)
    mu=h@(beta[-1]+T[:,None]*np.array(par['drift'][i][j])).T
    v=np.sum((h@cov)*h,axis=1)[:,None]*T
    eps=np.cumsum(rng.multivariate_normal([0.,0.],cov,size=(N,15)),axis=1)
    paths=mu[:,:,None]+eps[:,:,0].T+h[:,1,None,None]*eps[:,:,1].T
    scales[key]=dict(innovation_cov=cov.tolist())
   exact=mu[:,:,None]+np.sqrt(v[:,:,None])*ndtri(tau)
   if model=='cbd':
    mu=logmx(mu);exact=logmx(exact)
   np.testing.assert_allclose(mu,eta0[i,j],rtol=0,atol=1e-10)
   q=np.quantile(paths,tau,axis=-1,overwrite_input=True).transpose(1,2,0)
   if model=='cbd':q=logmx(q)
   quant[i,j]=q
   check.append([key,np.abs(q-exact).mean(),np.abs(q-exact).max()])
   del paths
 df[SCHEMA['optional_quantiles']]=quant.reshape(-1,9)
 validate(df)
 df.to_csv(folder/'predictions.csv',index=False,encoding='utf-8-sig',mode='x')
 saved=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
 validate(saved);np.testing.assert_array_equal(saved.pred_mx,df.pred_mx)
 pd.DataFrame(check,columns=['population','mean_abs_MC_error_log','max_abs_MC_error_log']).to_csv(folder/'mc_check.csv',index=False)
 (folder/'simulation.json').write_text(json.dumps(dict(model=model,seed=seed,spawn_key=stream.spawn_key,paths=N,fitted_through=2004,forecast=[2005,2019],ages=[20,100],innovation='Gaussian, sample covariance ddof=1',scales=scales),indent=2),encoding='utf8')
 print(model,'PASS',len(saved),'MC error',np.mean([r[1] for r in check]),flush=True)

