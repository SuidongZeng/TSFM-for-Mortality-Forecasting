# Adapted from the project simpleNN train.py. Embedding indices 0:81, 81:98, 98:100.
import json,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from 实验数据 import lifetables as lt
from .verify import SCHEMA,expected_keys,verify
QUANTILES=np.array([.025,.25,.5,.75,.975])

@njit
def activation(z):
    return np.tanh(z)

@njit
def validation(params, objects, features, y, indices, first_dense, weights):
    loss = 0.
    for i in indices:
        ai,ci,si = objects[i]
        weight=weights[ci-81]
        t,co = features[i]
        z = (params[ai]*params[first_dense] + params[ci]*params[first_dense+1]
             + params[si]*params[first_dense+3] + params[first_dense+4])
        h = activation(z)
        previous = 0.
        for k in range(5):
            off = first_dense+5+4*k
            pred = params[off]*h + params[off+1]*t + params[off+2]*co + params[off+3]
            err = y[i]-pred
            loss += weight*max(QUANTILES[k]*err,(QUANTILES[k]-1)*err)/5
            if k==2:
                loss += weight*abs(err)
            if k>0:
                loss += weight*max(0.,previous-pred)
            previous = pred
    return loss/len(indices)

@njit
def fit(objects, features, y, num_ages, seed, train, valid, replay, weights, trace):
    np.random.seed(seed)
    first_dense = num_ages + 17 + 2
    nparam = first_dense + 25
    params = np.zeros(nparam)
    params[:first_dense+1] = np.random.uniform(-.05,.05,first_dense+1)
    params[first_dense+1:first_dense+4] = np.random.uniform(-.05,.05,3)
    for k in range(5):
        off = first_dense+5+4*k
        params[off:off+3] = np.random.uniform(-.05,.05,3)
        params[off+3] = (k-2)*.025
    grad = np.zeros_like(params)
    momentum = np.zeros_like(params)
    velocity = np.zeros_like(params)
    qpred = np.zeros(5)
    dy = np.zeros(5)
    rates = np.zeros(500)
    best_loss = np.inf
    stale = 0
    epoch_best = 0
    factor1 = 1.
    factor2 = 1.
    lr = .001
    use_validation = len(valid)>0
    epochs = 500 if use_validation else len(replay)
    for epoch in range(epochs):
        if not use_validation:
            lr = replay[epoch]
        rates[epoch] = lr
        np.random.shuffle(train)
        for start in range(0,len(train),32):
            end = min(start+32,len(train))
            grad[:] = 0.
            for j in range(start,end):
                i = train[j]
                ai,ci,si = objects[i]
                t,co = features[i]
                factor = (1./.6) if np.random.random()>=.4 else 0.
                z = (params[ai]*params[first_dense] + params[ci]*params[first_dense+1]
                     + params[si]*params[first_dense+3] + params[first_dense+4])
                h = activation(z)
                for k in range(5):
                    off = first_dense+5+4*k
                    qpred[k] = params[off]*h*factor + params[off+1]*t + params[off+2]*co + params[off+3]
                    err = qpred[k]-y[i]
                    dy[k] = ((1-QUANTILES[k]) if err>0 else (-QUANTILES[k] if err<0 else 0.))/5
                    if k==2:
                        dy[k] += np.sign(err)
                for k in range(4):
                    if qpred[k]>qpred[k+1]:
                        dy[k] += 1.
                        dy[k+1] -= 1.
                dh = 0.
                for k in range(5):
                    off = first_dense+5+4*k
                    g = dy[k]
                    grad[off] += g*h*factor
                    grad[off+1] += g*t
                    grad[off+2] += g*co
                    grad[off+3] += g
                    dh += g*params[off]*factor
                dz = dh*(1-h*h)
                grad[ai] += dz*params[first_dense]
                grad[ci] += dz*params[first_dense+1]
                grad[first_dense] += dz*params[ai]
                grad[first_dense+1] += dz*params[ci]
                grad[si] += dz*params[first_dense+3]
                grad[first_dense+3] += dz*params[si]
                grad[first_dense+4] += dz
            factor1 *= .9
            factor2 *= .999
            for p in range(nparam):
                g = grad[p]/(end-start)
                momentum[p] = .9*momentum[p]+.1*g
                velocity[p] = .999*velocity[p]+.001*g*g
                params[p] -= lr*(momentum[p]/(1-factor1))/(np.sqrt(velocity[p]/(1-factor2))+1e-7)
        if use_validation:
            loss = validation(params,objects,features,y,valid,first_dense,weights)
            trace[epoch]=lr,loss
            if loss < best_loss-1e-6:
                epoch_best = epoch+1
                best_loss = loss
                stale = 0
            else:
                stale += 1
                if stale % 5 == 0:
                    lr = max(1e-6,lr*.5)
                if stale >= 20:
                    break
    return params, rates[:epoch_best] if use_validation else rates[:epochs], best_loss

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def train(run):
    cfg=read(run/'config.json')
    pops=cfg['population_codes']
    assert pops==SCHEMA['population_codes'] and not set(pops)&set(read(run/'run.json')['excluded_pops'])
    assert cfg['quantiles']==QUANTILES.tolist()
    logs=run/'logs'
    shutil.copyfile(__file__,logs/'simplenn.py')
    idx=pd.MultiIndex.from_product([pops,cfg['sex'],range(20,101),range(1950,2005)],names=['pop','sex','age','year'])
    data=lt.load(years=(1950,2004),ages=(20,100))
    mx=data.set_index(idx.names).mx.reindex(idx)
    bad=mx[~np.isfinite(mx)|(mx<=0)]
    if len(bad):raise ValueError(bad.to_string())
    z=np.log(mx.to_numpy().reshape(17,2,81,55))
    np.savez_compressed(logs/'history.npz',log_mx=z,pops=pops,sex=cfg['sex'],years=np.arange(1950,2005),ages=np.arange(20,101))
    y=(z[...,3:]-(z[...,:-3]+z[...,1:-2]+z[...,2:-1])/3).ravel()
    c,g,a,t=np.indices((17,2,81,52)).reshape(4,-1)
    objects=np.column_stack((a,81+c,98+g))
    features=np.column_stack((t,t-a))/cfg['scale']
    tr=np.flatnonzero(t+1953<=1989)
    va=np.flatnonzero(t+1953>=1990)
    assert len(tr)==101898 and len(va)==41310
    w=np.array([cfg['population'][p] for p in pops],float)
    w=w/w.mean()
    dest=run/'weights/best'
    dest.mkdir(parents=True)
    rows=[]
    print('train',len(tr),'validation',len(va),flush=True)
    for seed in cfg['seeds']:
        trace=np.full((500,2),np.nan)
        _,rates,best=fit(objects,features,y,81,seed,tr.copy(),va,np.empty(0),w,trace)
        p,_,_=fit(objects,features,y,81,seed,tr.copy(),np.empty(0,dtype=np.int64),rates,w,trace)
        assert len(rates)>0 and np.isfinite(p).all()
        check=validation(p,objects,features,y,va,100,w)
        assert abs(check-best)<1e-10
        np.savez(dest/f'{seed}.npz',params=p,rates=rates,reference=1952,scale=80)
        log=pd.DataFrame(trace,columns=['lr','val_loss']).dropna()
        log.index+=1
        log.to_csv(logs/f'{seed}.csv',index_label='epoch')
        rows.append(dict(seed=seed,epochs=len(log),best_epoch=len(rates),val_loss=best))
        pd.DataFrame(rows).to_csv(logs/'members.csv',index=False)
        print(rows[-1],flush=True)
    shutil.copyfile(run/'config.json',dest/'config.json')

if __name__=='__main__':
    train(Path(sys.argv[1]))
