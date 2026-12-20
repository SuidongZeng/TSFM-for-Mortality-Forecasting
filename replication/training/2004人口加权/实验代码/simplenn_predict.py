"""Analytic ensemble expectation and nine quantiles of the path mixture."""
from .simplenn import read,QUANTILES,SCHEMA,expected_keys,verify
from pathlib import Path
import sys,shutil
import numpy as np
from scipy.stats import qmc
from numba import njit,prange,set_num_threads,get_num_threads

def distribution(p,scale,ref):
    c,g,a=np.indices((17,2,81)).reshape(3,-1)
    h=np.tanh(p[a]*p[100]+p[81+c]*p[101]+p[98+g]*p[103]+p[104])
    t=(np.arange(2004,2019)-ref)[None,:,None]
    o=p[105:].reshape(5,4)
    return np.sort(h[:,None,None]*o[:,0]+t/scale*o[:,1]+(t-a[:,None,None])/scale*o[:,2]+o[:,3],axis=-1)

def expectation(q,tail):
    coeff=np.zeros((18,15))
    b=np.zeros((len(tail),18))
    b[:,:3]=tail
    result=np.empty((len(tail),15))
    for h in range(15):
        b[:,h+3]=b[:,h:h+3].mean(1)
        coeff[h+3]=coeff[h:h+3].mean(0)
        coeff[h+3,h]=1
        x=q[:,:h+1]*coeff[h+3,:h+1,None]
        gap=np.diff(x,axis=-1)
        ratio=np.divide(np.expm1(gap),gap,out=np.ones_like(gap),where=gap!=0)
        mgf=.025*(np.exp(x[...,0])+np.exp(x[...,-1]))
        mgf+=(np.diff(QUANTILES)*np.exp(x[...,:-1])*ratio).sum(-1)
        result[:,h]=np.exp(b[:,h+3]+np.log(mgf).sum(1))
    return result

@njit(parallel=True)
def simulate(q,tail,j,f):
    nm,ns,H=j.shape
    out=np.empty((len(tail),H,9))
    avg=np.empty((len(tail),H))
    for i in prange(len(tail)):
        paths=np.empty((H,nm*ns))
        for m in range(nm):
            for s in range(ns):
                a,b,c=tail[i]
                for h in range(H):
                    k=j[m,s,h]
                    d=q[m,i,h,k]+f[m,s,h]*(q[m,i,h,k+1]-q[m,i,h,k])
                    a,b,c=b,c,(a+b+c)/3+d
                    paths[h,m*ns+s]=c
        for h in range(H):
            v=np.sort(paths[h])
            avg[i,h]=np.exp(v).mean()
            for k in range(9):
                pos=(k+1)*(len(v)-1)/10
                ix=int(pos)
                out[i,h,k]=v[ix]+(pos-ix)*(v[ix+1]-v[ix])
    return out,avg

def main(run):
    cfg=read(run/'config.json')
    tail=np.load(run/'logs/history.npz')['log_mx'][...,-3:].reshape(-1,3)
    models=[]
    for seed in cfg['seeds']:
        with np.load(run/f'weights/best/{seed}.npz') as w:
            models.append(distribution(w['params'],w['scale'],w['reference']))
    point=np.mean([expectation(q,tail) for q in models],axis=0)
    u=np.stack([qmc.Sobol(15,scramble=True,seed=s).random_base2(11) for s in cfg['seeds']])
    j=np.clip(np.searchsorted(QUANTILES,u)-1,0,3)
    f=np.clip((u-QUANTILES[j])/(QUANTILES[j+1]-QUANTILES[j]),0,1)
    set_num_threads(min(8,get_num_threads()))
    quant,avg=simulate(np.stack(models),tail,j,f)
    err=np.abs(avg/point-1)
    print('analytic vs Sobol mean absolute relative difference, max',err.mean(),err.max(),flush=True)
    assert err.mean()<.001 and err.max()<.01
    np.savez(run/'logs/integration_check.npz',relative_error=err)
    shutil.copyfile(__file__,run/'logs/simplenn_predict.py')
    d=expected_keys().to_frame(index=False)
    d['pred_mx']=point.ravel()
    d[SCHEMA['optional_quantiles']]=quant.reshape(-1,9)
    dest=run/'evaluation/base'/cfg['protocol']
    dest.mkdir(parents=True)
    d.to_csv(dest/'predictions.csv',index=False,encoding='utf-8-sig',mode='x')
    verify(dest)
    print(dest)

if __name__=='__main__':
    main(Path(sys.argv[1]))
