"""Run with python -m 实验代码.mt3w from the project root."""
from datetime import datetime
from pathlib import Path
import hashlib, json, shutil, sys
import numpy as np
import pandas as pd
import torch, sklearn
from 实验数据 import lifetables as lt
from . import paper_mt3w_core as core
from .verify import SCHEMA, verify

root = Path(__file__).resolve().parents[1]

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def main():
    now = datetime.now().astimezone()
    run = root/'实验记录'/f'{now:%Y%m%d_%H%M%S}_MT3w_Val15_Refit'
    run.mkdir()
    print(run, flush=True)
    logs = run/'logs'
    logs.mkdir()
    weights = run/'weights/final'
    weights.mkdir(parents=True)
    pops = SCHEMA['population_codes']
    sexes = SCHEMA['sex']
    assert len(pops)==17 and SCHEMA['ages']==[20,100] and SCHEMA['forecast']==[2005,2019]
    save(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',
        base=dict(model='MT3 w',init='random'),output_schema='annual_v2',
        excluded_pops=lt.EXCLUDED_POPS,parent=None,initial_weights=None))
    save(run/'config.json',dict(model='MT3 w',population=pops,sex=sexes,ages=[20,100],
        train=[1950,1989],validation=[1990,2004],forecast=[2005,2019],refit=[1950,2004],budget="fixed 250 epochs per fit",
        separate_sexes=True,clusters=3,kmeans_seed=0,n_init=50,epochs=250,
        batch=core.BATCH,optimizer='Adam',lr=0.0005,loss='sum_country mean((pred-mx)^2/mx)',
        seeds=list(range(23001,23004)),shuffle_seed=23000,ensemble='arithmetic mean',
        python=sys.executable,torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
        gpu=torch.cuda.get_device_name(),source_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()))
    for f in (core.__file__,__file__):
        shutil.copy2(f,logs)
    assert tuple(json.loads((run/'run.json').read_text(encoding='utf8'))['excluded_pops'])==lt.EXCLUDED_POPS
    keys=['pop','sex','age','year']
    ages=range(20,101)
    for stage,cutoff,stop in [('validation',1989,2004),('refit',2004,2019)]:
        outputs=[]
        for sex in sexes:
            data=lt.load(sex=sex,years=(1950,cutoff),ages=(20,100))
            idx=pd.MultiIndex.from_product([pops,range(1950,cutoff+1),ages],names=['pop','year','age'])
            panels=data.set_index(idx.names).mx.reindex(idx).to_numpy().reshape(17,cutoff-1949,81)
            assert len(data)==len(idx) and np.isfinite(panels).all() and panels.min()>0
            first=[1950]*17
            labels,changes=core.clusters(panels,first,cutoff)
            save(logs/f'{stage}_{sex}.json',dict(labels=dict(zip(pops,labels.tolist())),changes=changes,
                train_sha256=hashlib.sha256(panels.tobytes()).hexdigest()))
            print(stage,sex,labels,flush=True)
            pred=core.fit(panels,first,cutoff,stop,20,labels,weights/f'{stage}_{sex}.pt')
            index=pd.MultiIndex.from_product([pops,[sex],ages,range(cutoff+1,stop+1)],names=keys)
            outputs.append(pd.Series(pred.transpose(0,2,1).ravel(),index=index,name='pred_mx'))
        d=pd.concat(outputs).sort_index().reset_index()
        assert len(d)==41310 and np.isfinite(d.pred_mx).all() and d.pred_mx.min()>0
        if stage=='validation':
            d.to_csv(logs/'validation.csv',index=False)
    out=run/'evaluation/final/MT3w_2005_2019'
    out.mkdir(parents=True)
    d.to_csv(out/'predictions.csv',index=False)
    verify(out)
    print('PASS',run.name)

if __name__=='__main__':
    main()
