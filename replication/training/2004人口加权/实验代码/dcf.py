import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
from pathlib import Path
from .deaths_curve import forecast
from .verify import SCHEMA,expected_keys,verify
from 实验数据 import lifetables as lt
import json,shutil,scipy
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
MODEL='Deaths Curve Framework'
pops,sexes=SCHEMA['population_codes'],SCHEMA['sex']

def inputs(end,excluded):
    assert set(excluded)==set(lt.EXCLUDED_POPS) and not set(excluded).intersection(pops)
    idx=pd.MultiIndex.from_product([pops,range(1950,end+1),range(20,101)])
    tables=[]
    for key in ['Deaths','Exposures']:
        file=ROOT/'inputs'/'hmd'/(key+'_1x1.txt')
        with file.open(encoding='ascii') as f:
            next(f);next(f)
            assert next(f).split()=='PopName Year Age Female Male Total'.split()
            rows=[]
            for line in f:
                r=line.split()
                if r and r[0] in pops and 1950<=int(r[1])<=end and r[2].isdigit() and 20<=int(r[2])<=100:
                    rows.append((r[0],int(r[1]),int(r[2]),float(r[3]),float(r[4])))
        d=pd.DataFrame(rows,columns=['pop','year','age',*sexes]).set_index(['pop','year','age'],verify_integrity=True).reindex(idx)
        assert np.isfinite(d.values).all() and (d.values>=0).all()
        tables.append(d)
    for sex in sexes:
        m=lt.load(sex=sex,years=(1950,end),ages=(20,100)).set_index(['pop','year','age'],verify_integrity=True).mx.reindex(idx)
        d,e=[t[sex] for t in tables]
        assert (d[e==0]==0).all() and (m>0).all() and np.isfinite(m).all()
        for p in pops:
            yield p,sex,[np.ascontiguousarray(a.loc[p].to_numpy().reshape(-1,81)) for a in (m,d,e)]


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def main():
    now=datetime.now().astimezone()
    run=ROOT/'实验记录'/now.strftime('%Y%m%d_%H%M%S_Deaths_Curve_Framework')
    print(run,flush=True)
    logs=run/'logs'
    logs.mkdir(parents=True)
    for name in ['dcf.py','deaths_curve.py']:
        shutil.copyfile(Path(__file__).with_name(name),run/name)
    write(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',
        base=dict(model=MODEL,original_sha256='854d8b7295d5ff204b08eb3cfa0985f80bc745ad824e034e31b7fdea9c3164f5'),
        excluded_pops=list(lt.EXCLUDED_POPS),output_schema='annual_v2',parent=None,initial_weights=None))
    write(run/'config.json',dict(model=MODEL,countries=pops,sex=sexes,ages=[20,100],train=[1950,1989],
        validation=[1990,2004],refit=[1950,2004],test=[2005,2019],numpy=np.__version__,scipy=scipy.__version__,
        counts='最新HMD数据 Deaths and Exposures 1x1 2026-11-11',zero_exposure='zero deaths only, zero Poisson contribution',
        history_tail='Kannisto 89-100 to 120',forecast_tail='Kannisto 85-96 to 100'))
    excluded=json.loads((run/'run.json').read_text(encoding='utf8'))['excluded_pops']
    for end in (1989,2004):
        forecasts={}
        for p,s,x in inputs(end,excluded):
            pred,notes=forecast(np.arange(1950,end+1),*x,20,15)
            notes['zero_exposure']=(np.argwhere(x[2]==0)+[1950,20]).tolist()
            write(logs/f'{end}_{p}_{s}.json',notes)
            forecasts[p,s]=pred
        df=expected_keys().to_frame(index=False)
        df.year+=end-2004
        df['pred_mx']=np.concatenate([forecasts[p,s].T.ravel() for p in pops for s in sexes])
        if end==1989:
            df.to_csv(logs/'validation.csv',index=False)
        else:
            out=run/'evaluation'/'final'/'Deaths_Curve_Framework'
            out.mkdir(parents=True)
            df.to_csv(out/'predictions.csv',index=False)
            verify(out)
        print(end,len(df),flush=True)

if __name__=='__main__':
    main()
