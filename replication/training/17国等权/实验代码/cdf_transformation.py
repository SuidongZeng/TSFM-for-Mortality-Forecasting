"""CDF Transformation. Original reproduce_cdf.py lines 60–105, plus project IO."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import warnings, shutil, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from 实验数据 import lifetables as lt
from .verify import SCHEMA,expected_keys,verify
from scipy.optimize import isotonic_regression
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
import statsmodels

MODEL = "CDF Transformation"
def predict_scores(scores, horizon):
    forecasts, labels = [], []
    for component in scores.T:
        candidates = []
        for trend, damped, name in [(None, False, "A,N,N"), ("add", False, "A,A,N"),
                                     ("add", True, "A,Ad,N")]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                fitted = ETSModel(component, error="add", trend=trend, damped_trend=damped,
                                  initialization_method="estimated").fit(disp=False, maxiter=1000)
            if fitted.mle_retvals["converged"] and np.isfinite(fitted.aicc):
                path = np.asarray(fitted.forecast(horizon))
                if np.isfinite(path).all():
                    candidates.append((fitted.aicc, name, path))
        if not candidates:
            raise ValueError("No converged ETS specification with finite AICc")
        _, name, path = min(candidates, key=lambda candidate: candidate[0])
        labels.append(name)
        forecasts.append(path)
    return np.stack(forecasts, axis=1), labels


def forecast(mortality, horizon):
    # Constant within-year force: survival through age x is exp(-sum through x of m).
    # The remaining survival mass is the terminal bin, whose fixed CDF of 1 is excluded.
    cumulative_hazard = np.cumsum(mortality, axis=1)
    logit = cumulative_hazard + np.log(-np.expm1(-cumulative_hazard))
    assert np.allclose(np.logaddexp(0, logit), cumulative_hazard, rtol=1e-13, atol=1e-15)
    center = logit.mean(axis=0)
    left, singular, right = np.linalg.svd(logit - center, full_matrices=False)
    if not singular[5] > np.finfo(float).eps * max(logit.shape) * singular[0]:
        raise ValueError("Training input has fewer than six estimable principal components")
    score_path, forms = predict_scores(left[:, :6] * singular[:6], horizon)
    path = center + score_path @ right[:6]
    # First differencing requires nondecreasing CDFs. In a crossing row project
    # the logits onto increasing sequences with a negligible strictly positive step.
    minimum_step = 1e-10 * np.arange(path.shape[1])
    crossing = np.any(np.diff(path, axis=1) <= 0, axis=1)
    for year in np.flatnonzero(crossing):
        path[year] = isotonic_regression(path[year] - minimum_step).x + minimum_step
    # Adjacent log survival differences are -log(1 - q). This is equivalent to
    # inverse logit, first differencing of CDF, then conversion to central rates.
    cumulative = np.logaddexp(0, path)
    future = np.diff(cumulative, axis=1, prepend=0)
    assert np.isfinite(future).all() and (future > 0).all()
    return future, forms, int(crossing.sum())



ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA='0e3ed62c6a46b24418b7eeb142699e8a5e18b02d954c111fb1232c9b1bced9e1'
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def main():
    now=datetime.now().astimezone()
    run=ROOT/'实验记录'/now.strftime('%Y%m%d_%H%M%S_CDF_Transformation')
    run.mkdir()
    print(run,flush=True)
    pops,sexes=SCHEMA['population_codes'],SCHEMA['sex']
    write(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',
        base=dict(model=MODEL,source_sha256=SOURCE_SHA),excluded_pops=list(lt.EXCLUDED_POPS),
        output_schema='annual_v2',parent=None,initial_weights=None))
    write(run/'config.json',dict(model=MODEL,countries=pops,sex=sexes,ages=[20,100],
        train=[1950,1989],validation=[1990,2004],refit=[1950,2004],test=[2005,2019],
        components=6,selection='independent ETS by training AICc for each PC, country and sex',
        python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        statsmodels=statsmodels.__version__))
    shutil.copyfile(__file__,run/Path(__file__).name)
    excluded=json.loads((run/'run.json').read_text(encoding='utf8'))['excluded_pops']
    assert set(excluded)==set(lt.EXCLUDED_POPS) and not set(excluded).intersection(pops)
    logs=run/'logs'
    logs.mkdir()
    notes=[]
    for end in [1989,2004]:
        data=pd.concat([lt.load(sex=s,years=(1950,end),ages=(20,100)) for s in sexes])
        idx=pd.MultiIndex.from_product([pops,sexes,range(1950,end+1),range(20,101)])
        x=data.set_index(['pop','sex','year','age'],verify_integrity=True).mx.reindex(idx).to_numpy()
        assert len(data)==len(idx) and np.isfinite(x).all() and (x>0).all()
        predictions=[]
        for (country,sex),hist in zip([(p,s) for p in pops for s in sexes],x.reshape(-1,end-1949,81),strict=True):
            rates,forms,repairs=forecast(hist,15)
            predictions.append(rates.T.ravel())
            notes.append([end,country,sex,*forms,repairs])
        df=expected_keys().to_frame(index=False)
        df.year+=end-2004
        df['pred_mx']=np.concatenate(predictions)
        if end==1989:
            df.to_csv(logs/'validation.csv',index=False)
        else:
            out=run/'evaluation'/'final'/'CDF_Transformation'
            out.mkdir(parents=True)
            df.to_csv(out/'predictions.csv',index=False)
            verify(out)
        print(end,len(df),flush=True)
    pd.DataFrame(notes,columns=['train_end','pop','sex',*[f'PC{i}' for i in range(1,7)],'repairs']).to_csv(logs/'ets.csv',index=False)

if __name__=='__main__':
    main()
