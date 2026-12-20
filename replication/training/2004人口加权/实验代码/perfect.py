"""Run from project root with python -m 实验代码.perfect."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib, json, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy
import pandas as pd
from . import perfect_counts_model as model
from .verify import SCHEMA, verify
from 实验数据 import lifetables as lt

ROOT=Path(__file__).resolve().parents[1]
HMD=ROOT/'inputs'/'hmd'
POPS=SCHEMA['population_codes']
SEX=['female','male']
VERSION='2026-counts-independent-garch-ifm'

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def counts(name):
    file=HMD/(name+'_1x1.txt')
    keys=pd.MultiIndex.from_product([POPS,range(1950,2005),range(20,101)])
    rows=[]
    with file.open(encoding='ascii') as f:
        header=next(f).strip()
        next(f)
        assert next(f).split()==['PopName','Year','Age','Female','Male','Total']
        for line in f:
            parts=line.split()
            if not parts or parts[0] not in POPS or not ('1950'<=parts[1]<='2004'):
                continue
            if parts[2].isdigit() and 20<=int(parts[2])<=100:
                pop,y,a,fem,male,total=parts
                rows.append((pop,int(y),int(a),float(total),float(fem),float(male)))
    frame=pd.DataFrame(rows).set_index([0,1,2],verify_integrity=True).reindex(keys)
    x=np.ascontiguousarray(frame.values.reshape(17,55,81,3).transpose(0,3,1,2))
    assert np.isfinite(x).all() and (x>=0).all()
    err=np.abs(x[:,0]-x[:,1:].sum(axis=1)).max()
    assert err<=.021,(name,err)
    return x,dict(file=str(file),header=header,max_additivity_error=float(err),
                  selected_sha256=hashlib.sha256(x.tobytes()).hexdigest())

def main():
    assert SCHEMA['sex']==SEX and set(POPS)==set(lt.catalog()['pop']) and len(POPS)==17
    d,ds=counts('Deaths')
    e,es=counts('Exposures')
    def valid_starts(end):
        starts={}
        for i,pop in enumerate(POPS):
            n=end-1949
            invalid=(e[i,:,:n]<=0).any(axis=(0,2)) | (d[i,0,:n]<=0).any(axis=1)
            bad=np.flatnonzero(invalid)
            starts[pop]=1950+int(bad[-1]+1) if bad.size else 1950
            assert end-starts[pop]+1>=15
        return starts
    starts=valid_starts(1989)
    refit_starts=valid_starts(2004)
    print(starts,refit_starts)
    now=datetime.now().astimezone()
    run=ROOT/'实验记录'/f'{now:%Y%m%d_%H%M%S}_Perfect_Val15_Refit'
    run.mkdir()
    print(run,flush=True)
    logs=run/'logs'
    logs.mkdir()
    for source in [__file__,model.__file__]:
        shutil.copy2(source,logs)
    save(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',
        base=dict(model='Perfect',version=VERSION),excluded_pops=list(lt.EXCLUDED_POPS),
        output_schema='annual_v2',parent=None,initial_weights=None))
    excluded=json.loads((run/'run.json').read_text(encoding='utf8'))['excluded_pops']
    assert set(POPS).isdisjoint(excluded)
    save(run/'config.json',dict(populations=POPS,sex=SEX,ages=[20,100],actual_starts=starts,refit_starts=refit_starts,train=[1950,1989],
        validation=[1990,2004],refit=[1950,2004],forecast=[2005,2019],sources=[ds,es],
        numpy=np.__version__,scipy=scipy.__version__,python=sys.version,threads=1,
        selection='fixed specification; no tuning',quantiles=[]))
    for end,h,stage_starts in [(1989,15,starts),(2004,15,refit_starts)]:
        diag={}
        preds=[]
        for i,pop in enumerate(POPS):
            n=end-1949
            D,E=[np.ascontiguousarray(x[i,:,stage_starts[pop]-1950:n]) for x in (d,e)]
            rates,fit=model.predict(D,E,h,by_sex=True)
            assert fit['lc']['max_age_mean_log_reconciliation_error']<=1e-11
            assert np.isfinite(rates).all() and (rates>0).all()
            diag[pop]=fit
            preds.append(rates.transpose(0,2,1))
            save(logs/f'fit_{end}.json',diag)
            print(end,pop,flush=True)
        idx=pd.MultiIndex.from_product([POPS,SEX,range(20,101),range(end+1,end+h+1)],
                                       names=['pop','sex','age','year'])
        df=idx.to_frame(index=False)
        df['pred_mx']=np.stack(preds).ravel()
        if end==1989:
            df.to_csv(logs/'validation.csv',index=False)
        else:
            out=run/'evaluation/final/Perfect_2005_2019'
            out.mkdir(parents=True)
            df.to_csv(out/'predictions.csv',index=False)
            verify(out)
            print('PASS')
if __name__=='__main__':
    main()
