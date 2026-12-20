"""Run python -m 实验代码.lc_rh from project root."""
from .perfect import ROOT, POPS, SEX, counts, save, verify, lt
from datetime import datetime
from pathlib import Path
import shutil, json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize

def lc(y):
    a=y.mean(axis=0)
    u,s,v=np.linalg.svd(y-a,full_matrices=False)
    return a,v[0]*s[0]/np.sqrt(len(y)),u[:,0]*np.sqrt(len(y))

def rh(d,e):
    # log m(t,x) = a(x)+b(x)k(t)+gamma(t-x). Profile a exactly.
    n,m=d.shape
    c=np.arange(n)[:,None]+np.arange(m-1,-1,-1)
    j=np.arange(n+m-1,dtype=float)
    j-=j.mean()
    def detrend(g):
        return g-g.mean()-j*((g@j)/(j@j))
    # Cells without exposure contribute no information.
    d=np.where(e>0,d,0.)
    dx=d.sum(axis=0)
    assert (dx>0).all()
    _,b,k=lc(np.log((d+.5)/(e+1)))
    base=np.log(dx/e.sum(axis=0))
    sb=np.sqrt(dx)
    sk=np.sqrt((d*b**2).sum(axis=1)).clip(1)
    sg=np.sqrt(np.bincount(c.ravel(),d.ravel())).clip(1)
    scale=np.r_[sb,sk,sg]
    def unpack(z):
        b,k,g=np.split(z/scale,[m,m+n])
        k=k-k.mean()
        g=detrend(g)
        h=k[:,None]*b+g[c]
        a=np.log(dx/(e*np.exp(h)).sum(axis=0))
        return a,b,k,g,a+h
    def objective(z):
        a,b,k,g,eta=unpack(z)
        mu=e*np.exp(eta)
        r=mu-d
        dk=r@b
        dg=np.bincount(c.ravel(),r.ravel())
        grad=np.r_[k@r,dk-dk.mean(),detrend(dg)]/scale
        return (mu-e*np.exp(base)-d*(eta-base)).sum(),grad
    fit=minimize(objective,np.r_[b,k,np.zeros_like(j)]*scale,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=5000,ftol=1e-14,gtol=1e-7,maxcor=30))
    if not fit.success:
        raise RuntimeError(fit.message)
    a,b,k,g,_=unpack(fit.x)
    assert abs(g.sum())<1e-7 and abs(g@j)<1e-7
    return a,b,k,g,dict(iterations=int(fit.nit),max_scaled_grad=float(abs(fit.jac).max()),
                        zero_exposure=int((e==0).sum()))

def forecast(a,b,k,g):
    bsum=b.sum()
    assert abs(bsum)>1e-10
    b,k=b/bsum,k*bsum
    drift=np.diff(k).mean()
    logmx=a+(k[-1]+np.arange(1,16)[:,None]*drift)*b
    if g is not None:
        # Known cohorts retain their fitted effect; new cohorts use driftless RW.
        idx=len(k)+np.arange(15)[:,None]+np.arange(len(a)-1,-1,-1)
        logmx+=g[np.minimum(idx,len(g)-1)]
    return np.exp(logmx).T,dict(a=a.tolist(),b=b.tolist(),k=k.tolist(),drift=float(drift),
                                gamma=None if g is None else g.tolist())

def run(name):
    folder=ROOT/'实验记录'
    now=datetime.now().astimezone()
    path=folder/f'{now:%Y%m%d_%H%M%S}_{name}_Val15_Refit'
    logs=path/'logs'
    logs.mkdir(parents=True)
    print(path,flush=True)
    save(path/'run.json',dict(id=path.name,created_at=now.isoformat(),mode='baseline',
        base=dict(model=name),output_schema='annual_v2',excluded_pops=list(lt.EXCLUDED_POPS),
        parent=None,initial_weights=None))
    excluded=json.loads((path/'run.json').read_text(encoding='utf8'))['excluded_pops']
    assert set(POPS).isdisjoint(excluded) and len(POPS)==17
    for src in [Path(__file__),Path(__file__).with_name('perfect.py')]:
        shutil.copy2(src,logs)
    cfg=dict(model=name,populations=POPS,sex=SEX,ages=[20,100],train=[1950,1989],
             validation=[1990,2004],refit=[1950,2004],forecast=[2005,2019],quantiles=[],
             period='random walk with drift',selection='fixed, no tuning',
             numpy=np.__version__,scipy=scipy.__version__)
    if name=='RH':
        d,ds=counts('Deaths')
        e,es=counts('Exposures')
        cfg.update(sources=[ds,es],method='Poisson RH, cohort loading 1, zero mean and linear trend of gamma',
                   cohort='random walk without drift',zero_exposure='omit cell')
    else:
        cfg.update(method='rank-one SVD of age-centered log mx, no recalibration',source='lifetables.load')
    save(path/'config.json',cfg)
    for end in [1989,2004]:
        params={}
        points=[]
        n=end-1949
        for i,pop in enumerate(POPS):
            for j,sex in enumerate(SEX,1):
                if name=='LC':
                    frame=lt.load(pop,sex,years=(1950,end),ages=(20,100))
                    y=frame.pivot(index='year',columns='age',values='mx').to_numpy()
                    assert y.shape==(n,81) and (y>0).all()
                    a,b,k=lc(np.log(y))
                    g,info=None,{}
                else:
                    a,b,k,g,info=rh(d[i,j,:n],e[i,j,:n])
                point,par=forecast(a,b,k,g)
                assert (point>0).all() and np.isfinite(point).all()
                params[pop+'_'+sex]={**par,**info}
                points.append(point)
        save(logs/f'fit_{end}.json',params)
        idx=pd.MultiIndex.from_product([POPS,SEX,range(20,101),range(end+1,end+16)],
                                       names=['pop','sex','age','year'])
        df=idx.to_frame(index=False)
        df['pred_mx']=np.stack(points).ravel()
        if end==1989:
            df.to_csv(logs/'validation.csv',index=False)
        else:
            out=path/'evaluation/final'/f'{name}_2005_2019'
            out.mkdir(parents=True)
            df.to_csv(out/'predictions.csv',index=False)
            verify(out)
        print(name,end,len(df),'PASS',flush=True)

if __name__=='__main__':
    for name in ['LC','RH']:
        run(name)
