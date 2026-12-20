"""QLC_NNJC median. Adapted from original train.py branches, fit, forecast."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import csv, json, shutil, sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from 实验数据 import lifetables as lt
from .verify import SCHEMA,expected_keys,verify
def branches(params, countries, blocks):
    ea, wa, ba, eb, wb, bb, wl, bl, wk, bk = params
    alpha = ba + ea[countries] @ wa
    beta = bb + eb[countries] @ wb
    hidden = np.einsum('nhi,hi->nh', blocks, wl) + bl
    index = hidden @ wk + bk
    return alpha, beta, hidden, index


def fit(training, temp, validation=None, rates=None):
    # One vector per country and year, with a common loss across all observed cells.
    country_ids = np.repeat(np.arange(len(training)), [len(grid) for grid in training])
    log_rates = np.log(np.concatenate(training))
    age_count = log_rates.shape[1]
    center = log_rates.mean(axis=0)
    minimum = np.min(log_rates)
    span = np.max(log_rates) - minimum
    response = (log_rates - minimum) / span
    padding = (-age_count) % 4
    inputs = np.pad(log_rates - center, ((0, 0), (0, padding)))
    blocks = inputs.reshape(len(inputs), -1, 4)
    width = blocks.shape[1]
    rng = np.random.default_rng(20241204)
    # With a single sex, each linear sex embedding contributes a common bias.
    params = [
        rng.normal(0, .05, (len(training), 5)), rng.normal(0, .05, (5, age_count)), response.mean(axis=0),
        rng.normal(0, .05, (len(training), 5)), rng.normal(0, .05, (5, age_count)), np.full(age_count, .1),
        np.full((width, 4), .25), np.zeros(width), np.full(width, 1 / width), np.zeros(1),
    ]
    moment = [np.zeros_like(p) for p in params]
    velocity = [np.zeros_like(p) for p in params]
    steps = 0
    best_loss = np.inf
    best = None
    schedule = []
    scores = []
    with (temp / 'fit_log.csv').open('w', encoding='ascii', newline='') as stream:
        log = csv.writer(stream)
        log.writerow(('epoch', 'learning_rate', 'training_pinball_loss'))
        for epoch in range(1, 1801):
            rate = .003 if epoch <= 1000 else .001 if epoch <= 1500 else .0003
            shuffled = rng.permutation(len(blocks))
            for begin in range(0, len(shuffled), 128):
                if rates is not None:
                    if steps == len(rates):
                        break
                    rate = rates[steps]
                schedule.append(rate)
                batch = shuffled[begin:begin + 128]
                ids, x, y = country_ids[batch], blocks[batch], response[batch]
                alpha, beta, hidden, index = branches(params, ids, x)
                d_alpha = np.sign(alpha + beta * index[:, None] - y) * (.5 / y.size)
                d_beta = d_alpha * index[:, None]
                d_index = np.sum(d_alpha * beta, axis=1)
                d_hidden = d_index[:, None] * params[8]
                by_country = np.eye(len(training))[ids].T
                gradients = [
                    by_country @ (d_alpha @ params[1].T), params[0][ids].T @ d_alpha, d_alpha.sum(axis=0),
                    by_country @ (d_beta @ params[4].T), params[3][ids].T @ d_beta, d_beta.sum(axis=0),
                    np.einsum('nh,nhi->hi', d_hidden, x), d_hidden.sum(axis=0),
                    d_index @ hidden, np.array([d_index.sum()]),
                ]
                steps += 1
                corrected = rate * np.sqrt(1 - .999 ** steps) / (1 - .9 ** steps)
                for p, g, m, v in zip(params, gradients, moment, velocity):
                    m *= .9
                    m += .1 * g
                    v *= .999
                    v += .001 * g ** 2
                    p -= corrected * m / (np.sqrt(v) + 1e-8)
            alpha, beta, _, index = branches(params, country_ids, blocks)
            loss = .5 * np.mean(np.abs(alpha + beta * index[:, None] - response))
            if not np.isfinite(loss):
                raise ValueError('Non-finite optimization loss')
            log.writerow((epoch, rate, loss))
            if validation is not None:
                obs, weights = validation
                k = index.reshape(len(training), -1)
                future = k[:, -1:] + np.diff(k, axis=1).mean(1, keepdims=True)*np.arange(1,16)
                a,b = branches(params, np.arange(len(training)), blocks[:len(training)])[:2]
                pred = minimum + span*(a[:,None,:] + b[:,None,:]*future[:,:,None])
                scores.append((epoch,steps,rate,loss,.5*np.average(np.abs(pred-obs).mean((1,2)),weights=weights)))
            if rates is not None and steps == len(rates):
                best_loss, best_epoch, best = loss, epoch, params
                break
            if loss < best_loss:
                best_loss = loss
                best_epoch = epoch
                best = [p.copy() for p in params]

    if rates is not None:
        assert schedule == rates
    np.save(temp/'rates.npy', schedule)
    if scores:
        pd.DataFrame(scores,columns=['epoch','steps','rate','train_scaled','val_log_pinball50']).to_csv(temp/'validation.csv',index=False)
    alpha, beta, _, index = branches(best, country_ids, blocks)
    final_index, drift = [], []
    for i in range(len(training)):
        series = index[country_ids == i]
        final_index.append(series[-1])
        drift.append(np.diff(series).mean())
    np.savez(temp / 'weights.npz', alpha=alpha[np.unique(country_ids, return_index=True)[1]],
             beta=beta[np.unique(country_ids, return_index=True)[1]], final_index=final_index,
             drift=drift, center=center, minimum=minimum, span=span,
             epoch=best_epoch, pinball_loss=best_loss, *best)
    print(f'FIT {temp.parent.name}: epoch {best_epoch}, pinball {best_loss:.8f}', flush=True)


def forecast(weights, horizon):
    years_ahead = np.arange(1, horizon + 1)
    index = weights['final_index'][:, None] + weights['drift'][:, None] * years_ahead
    scaled = weights['alpha'][:, None, :] + weights['beta'][:, None, :] * index[:, :, None]
    result = np.exp(weights['minimum'] + weights['span'] * scaled)
    if not np.isfinite(result).all() or not (result > 0).all():
        raise ValueError('Non-finite or nonpositive forecast')
    return result




root=Path(__file__).resolve().parents[1]
pops=SCHEMA['population_codes']
sexes=SCHEMA['sex']
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def create(name,config):
    now=datetime.now().astimezone()
    run=root/'实验记录'/(now.strftime('%Y%m%d_%H%M%S_')+name)
    run.mkdir()
    write(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',
          base=dict(model='QLC_NNJC',init='random'),output_schema='annual_v2',
          excluded_pops=list(lt.EXCLUDED_POPS),parent=None,initial_weights=None))
    write(run/'config.json',dict(config,protocol=name))
    shutil.copyfile(__file__,run/'qlc_nnjc.py')
    print(run,flush=True)
    return run

def data(run,sex,start,end):
    excluded=read(run/'run.json')['excluded_pops']
    assert set(excluded)==set(lt.EXCLUDED_POPS) and not set(pops).intersection(excluded)
    d=lt.load(sex=sex,years=(start,end),ages=(20,100))
    idx=pd.MultiIndex.from_product([pops,range(start,end+1),range(20,101)])
    x=d.set_index(['pop','year','age'],verify_integrity=True).mx.reindex(idx).to_numpy()
    assert len(x)==len(d) and np.isfinite(x).all() and (x>0).all()
    return x.reshape(17,-1,81)

def main():
    config=dict(model='QLC_NNJC',countries=pops,sex=sexes,fit='independent by sex, joint over countries',
        ages=[20,100],train=[1950,1989],validation=[1990,2004],refit=[1950,2004],test=[2005,2019],
        seed=20241204,tau=.5,batch=128,adam=[.9,.999,1e-8],epochs_rates=[[1000,.003],[500,.001],[300,.0003]],
        numpy=np.__version__,python=sys.version,selection='first minimum population weighted validation log pinball50 per sex, replay Adam steps from scratch')
    val=create('QLC_NNJC_Val15',config)
    run=create('QLC_NNJC',dict(config,validation_run=val.name))
    w=read(root/'实验配置/人口权重_2020.json')['population']
    budgets={}
    for sex in sexes:
        path=val/'weights'/sex
        path.mkdir(parents=True)
        fit(data(val,sex,1950,1989),path,(np.log(data(val,sex,1990,2004)),[w[p] for p in pops]))
        v=pd.read_csv(path/'validation.csv',float_precision='round_trip')
        row=v.loc[v.val_log_pinball50.idxmin()]
        budgets[sex]=row.to_dict()
    write(run/'budget.json',budgets)
    forecasts=[]
    for sex in sexes:
        path=run/'weights'/sex
        path.mkdir(parents=True)
        rates=np.load(val/'weights'/sex/'rates.npy')[:int(budgets[sex]['steps'])].tolist()
        fit(data(run,sex,1950,2004),path,rates=rates)
        with np.load(path/'weights.npz') as weights:
            forecasts.append(forecast(weights,15))
    df=expected_keys().to_frame(index=False)
    df['pred_mx']=np.stack(forecasts,axis=1).transpose(0,1,3,2).ravel()
    out=run/'evaluation'/'final'/'QLC_NNJC'
    out.mkdir(parents=True)
    df.to_csv(out/'predictions.csv',index=False)
    verify(out)

if __name__=='__main__':
    main()
