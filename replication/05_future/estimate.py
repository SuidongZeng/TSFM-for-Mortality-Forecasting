from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from scipy.optimize import least_squares
out=Path(__file__).resolve().parent
root=Path(__import__('os').environ['PKG'])
sys.path.insert(0,str(root/'training/2004人口加权'/'实验数据'))
import lifetables
keys=['pop','sex','age','year']
truth=lifetables.load(years=(2005,2019),ages=(20,100))[keys+['mx']]
def moments(z,years):
    x=z[...,years]
    mu,sd=x.mean(),x.std()
    u=(z-mu)/sd
    v=u[...,years]
    s=v.sum(2)
    a=((s.sum(1)**2-(s**2).sum(1))/(17*16*4)).mean()
    c=(v[:,:,0]*v[:,:,1]).mean()
    lags=[]
    for h in range(1,15):
        ok=years[h:] & years[:-h]
        lags.append((u[...,h:][...,ok]*u[...,:-h][...,ok]).mean() if ok.any() else np.nan)
    return dict(mean=mu,sd=sd,a=a,b=c-a,same=c,specific=1-c,rho=lags[0]),np.array(lags)
all_t=np.ones(15,bool)
bands={'all':slice(None),'20-44':slice(0,25),'45-64':slice(25,45),'65-86':slice(45,None),'75-85':slice(55,66)}
rows=[]; curves=[]
for model,folder,stamp in [('main','2004人口加权','154852'),('equal','17国等权','160052')]:
    f=root/'inputs'/('population' if model=='main' else 'equal')/'tf.csv'
    d=pd.read_csv(f).merge(truth,on=keys,validate='1:1')
    d['x0']=d.age-d.year+2005
    d=d.query('20<=x0<=86').sort_values(['x0','pop','sex','year'])
    q=d.filter(regex='^log_q').to_numpy()
    y=np.log(d.mx.to_numpy())
    g=ndtri(np.arange(1,10)/10)
    k=np.clip((q<y[:,None]).sum(1)-1,0,7)
    i=np.arange(len(y))
    d['z']=g[k]+(y-q[i,k])/(q[i,k+1]-q[i,k])*(g[k+1]-g[k])
    z=d.z.to_numpy().reshape(67,17,2,15)
    d['u']=(d.z-z.mean())/z.std()
    d[keys+['x0','z','u']].to_csv(out/(model+'_residuals.csv'),index=False)
    j=np.argmax(np.abs(d.z.to_numpy()))
    diag=d.iloc[[j]][keys+['z','log_q10','log_q20','log_q80','log_q90']].copy()
    diag['log_obs']=y[j]
    diag['variance_share']=d.u.iloc[j]**2/z.size
    diag.to_csv(out/(model+'_extreme.csv'),index=False)
    np.save(out/(model+'_z.npy'),z)
    for band,sl in bands.items():
        x=z[sl]
        for method in ['A','rank','clip4']:

            for omit in [None,0,5,10]:
                mask=all_t.copy()
                if omit is not None: mask[omit:omit+5]=False
                w=x.copy()
                if method=='rank':
                    sample=x[...,mask]
                    w[...,mask]=ndtri((rankdata(sample).reshape(sample.shape)-.5)/sample.size)
                if method=='clip4': w=np.clip(x,-4,4)
                p,l=moments(w,mask)
                rows.append(dict(model=model,band=band,method=method,omit=2005+omit if omit is not None else 'none',**p))
                if omit is not None: continue
                if band=='all' :
                    pars={'global':p['a'],'country':p['b'],'specific':p['specific'],'rho':p['rho']}
                    (out/(model+'_'+method+'_parameters.json')).write_text(json.dumps(pars,indent=2))
                h=np.arange(1,15)
                def acf(b): return b[0]+(1-b[0])*b[1]**h
                b=least_squares(lambda b:(acf(b)-l)*np.sqrt(15-h),[.3,.3],bounds=(0,.99999)).x
                for j in range(14):
                    curves.append(dict(model=model,band=band,method=method,h=j+1,emp=l[j],ar=p['rho']**(j+1),persistent_ar=acf(b)[j],share=b[0],phi=b[1]))
r=pd.DataFrame(rows)
r.to_csv(out/'estimates.csv',index=False)
c=pd.DataFrame(curves)
c.to_csv(out/'lags.csv',index=False)

