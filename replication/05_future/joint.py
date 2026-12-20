from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from scipy.optimize import least_squares, brentq
base=Path(__file__).resolve().parent
root=Path(__import__('os').environ['PKG'])
pred=root/'inputs/population/tf.csv'
import sys
sys.path.insert(0,str(root/'training/2004人口加权'/'实验数据'))
import lifetables
keys=['pop','sex','age','year']
d=pd.read_csv(base/'main_residuals.csv').merge(pd.read_csv(pred),on=keys).merge(lifetables.load(years=(2005,2019),ages=(20,100))[keys+['mx']],on=keys).sort_values(['x0','pop','sex','year'])
z=d.z.to_numpy().reshape(67,17,2,15)
q=d.filter(regex='^log_q').to_numpy().reshape(67,17,2,15,9)
obs=np.exp(-d.mx.to_numpy().reshape(z.shape).sum(-1))
grid=ndtri(np.arange(1,10)/10)
h=np.arange(1,15)
def match_ar(kappa):
    return brentq(lambda rho: np.average(rho**h,weights=15-h)-kappa,0.,1.,xtol=1e-14)

def fit(x):
    u=ndtri((rankdata(x).reshape(x.shape)-.5)/x.size)
    u/=u.std()
    s=u.sum(2); n=s.shape[1]
    a=((s.sum(1)**2-(s**2).sum(1))/(4*n*(n-1))).mean()
    c=(u[:,:,0]*u[:,:,1]).mean()
    l=np.array([(u[...,j:]*u[...,:-j]).mean() for j in h])
    w,r=least_squares(lambda p:np.sqrt(15-h)*(p[0]+(1-p[0])*p[1]**h-l),[.4,.4],bounds=(0,.99999)).x
    return a,c-a,l[0],np.average(l,weights=15-h),w,r
def simulate(v,Q,tail):
    # Precompute interpolation for all cohorts sharing the same draws
    k=np.searchsorted(grid,v).clip(1,8)-1
    f=(v-grid[k])/(grid[k+1]-grid[k])
    j=np.arange(15)
    low=np.minimum(v-grid[0],0); high=np.maximum(v-grid[-1],0)
    for row in Q:
        y=row[j,k]*(1-f)+row[j,k+1]*f
        if tail=='wide':
            y+=low*((row[:,4]-row[:,0])/(-grid[0])-(row[:,1]-row[:,0])/(grid[1]-grid[0]))
            y+=high*((row[:,8]-row[:,4])/grid[8]-(row[:,8]-row[:,7])/(grid[8]-grid[7]))
        yield np.exp(-np.exp(y).cumsum(1)[:,[4,9,14]])
N=10000
rng=np.random.default_rng(20261215)
ages=np.array([20,30,40,60,70,75,80,85])
idx=ages-20
actual=np.exp(-d.mx.to_numpy().reshape(z.shape).cumsum(-1))[idx][...,[4,9,14]]
names=np.sort(d['pop'].unique())
gap=abs(np.subtract.outer(np.arange(15),np.arange(15)))
bands={'all':slice(None),'20-44':slice(0,25),'45-64':slice(25,45),'65-86':slice(45,None)}
rows=[];pars=[]
def score(S,Y,labels,level):
    # age x unit x simulation x maturity
    lo,hi=np.quantile(S,[.05,.95],axis=2)
    scores=hi-lo+20*(np.maximum(lo-Y,0)+np.maximum(Y-hi,0))
    for i,j,t in np.ndindex(Y.shape):
        rows.append([model,fold,level,ages[i],labels[j],5*(t+1),Y[i,j,t],lo[i,j,t],hi[i,j,t],float(lo[i,j,t]<=Y[i,j,t]<=hi[i,j,t]),hi[i,j,t]-lo[i,j,t],scores[i,j,t]])
for fold in [-1,0,1,2]:
    test=np.arange(17)%3==fold
    fitset={}
    for label,sl in bands.items():
        a,b,rho,e,w,r=fit(z[sl,~test])
        c=a+b
        fitset[label]=(max(a,0),c,rho,e,w,r)
        pars.append([fold,label,a,max(a,0),c-max(a,0),1-c,rho,e,w,r,match_ar(e)])
    if fold==-1: continue
    n=test.sum()
    G=rng.normal(size=(1,1,N,15))
    C=rng.normal(size=(n,1,N,15))
    E=rng.normal(size=(n,2,N,15))
    for model in ['iid','AR','AR_matched','constant','mix','by_age','no_global','no_cross','alt_tail']:
        S=np.empty((len(ages),n,2,N,3))
        for label in (list(bands)[1:] if model=='by_age' else ['all']):
            sl=bands[label]
            ids=np.where(np.isin(idx,np.arange(67)[sl]))[0]
            a,c,rho,e,w,r=fitset[label]
            if model in ['no_global','no_cross','iid']: a=0.
            if model in ['no_cross','iid']: c=0.
            assert 0<=a<=c<=1
            K=e+(1-e)*np.eye(15)
            if model=='iid': K=np.eye(15)
            if model=='AR': K=rho**gap
            if model=='AR_matched': K=match_ar(e)**gap
            if model=='mix': K=w+(1-w)*r**gap
            V=(np.sqrt(a)*G+np.sqrt(c-a)*C+np.sqrt(1-c)*E)@np.linalg.cholesky(K).T
            for j,k in enumerate(np.where(test)[0]):
                for sex in range(2):
                    S[ids,j,sex]=np.array(list(simulate(V[j,sex],q[idx[ids],k,sex],'wide' if model=='alt_tail' else 'edge')))
        Y=actual[:,test].mean(2)
        P=S.mean(2)
        score(P,Y,names[test],'pair')
        score(P.mean(1,keepdims=True),Y.mean(1,keepdims=True),['fold'+str(fold)],'basket')
pd.DataFrame(pars,columns='fold band raw_a a b specific AR persistent mix_w mix_phi AR_matched'.split()).to_csv(base/'joint_parameters.csv',index=False)
f=pd.DataFrame(rows,columns='model fold level age unit horizon obs lo hi coverage width score'.split())
f.to_csv(base/'joint_detail.csv',index=False)
f.groupby(['level','horizon','model'])[['coverage','width','score']].mean().to_csv(base/'joint_summary.csv')
print(f[f.horizon==15].groupby(['level','model'])[['coverage','width','score']].mean().round(6))

