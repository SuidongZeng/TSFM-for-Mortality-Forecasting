"""Chronos-2 zero-shot."""
from datetime import datetime
from pathlib import Path
from importlib.metadata import version
import hashlib, json, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get('CHRONOS_WEIGHTS','models/chronos-2'))
HASHES = {'config.json':'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031',
          'model.safetensors':'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'}
OFFSET = 1e-8

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n',encoding='utf8')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    now = datetime.now().astimezone()
    run = ROOT/'实验记录'/f'{now:%Y%m%d_%H%M%S}_Chronos2_Val15_Refit'
    run.mkdir()
    print(run,flush=True)
    logs = run/'logs'
    logs.mkdir()
    temp = run/'temp'
    temp.mkdir()
    for key in ['TMP','TEMP','TMPDIR','HF_HOME','TORCH_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR']:
        os.environ[key] = str(temp)
    os.environ['HF_HUB_OFFLINE']='1'
    import numpy as np
    import pandas as pd
    import torch, chronos
    from chronos import Chronos2Pipeline
    from 实验数据 import lifetables as lt
    from .verify import SCHEMA, expected_keys, validate, verify
    checkout = Path(chronos.__file__).resolve().parents[2]
    commit = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    assert commit=='0aba28e9360b6355d5a919596c90b16c25939f02'
    assert version('chronos-forecasting')=='2.3.2'
    assert all(digest(WEIGHTS/key)==v for key,v in HASHES.items())
    pops, sexes = SCHEMA['population_codes'], SCHEMA['sex']
    assert len(pops)==17 and sexes==['female','male'] and SCHEMA['ages']==[20,100] and SCHEMA['forecast']==[2005,2019]
    base=dict(model='amazon/chronos-2',directory=str(WEIGHTS),sha256=HASHES,
              revision='29ec3766d36d6f73f0696f85560a422f50e8498c',commit=commit)
    save(run/'run.json',dict(id=run.name,created_at=now.isoformat(),mode='baseline',base=base,
        output_schema='annual_v2',excluded_pops=lt.EXCLUDED_POPS,parent=None,initial_weights=str(WEIGHTS/'model.safetensors')))
    save(run/'config.json',dict(model='Chronos-2',protocol='frozen zero-shot, fresh pipeline per stage',
        population_codes=pops,sex=sexes,ages=[20,100],train=[1950,1989],validation=[1990,2004],
        refit=[1950,2004],forecast=[2005,2019],updates=0,offset=OFFSET,transform='ln(mx+offset)',
        quantiles=SCHEMA['quantiles'],point='inverse native median',batch_size=81,seed=42,
        python=sys.executable,torch=torch.__version__,chronos=version('chronos-forecasting'),
        numpy=np.__version__,gpu=torch.cuda.get_device_name()))
    shutil.copy2(__file__,logs)
    torch.set_num_threads(4)
    audit=[]
    for stage,end in [('validation',1989),('refit',2004)]:
        torch.manual_seed(42)
        pipe=Chronos2Pipeline.from_pretrained(WEIGHTS,device_map='cuda',local_files_only=True)
        pipe.model.eval().requires_grad_(False)
        qs=list(pipe.model.chronos_config.quantiles)
        cols=[qs.index(q) for q in SCHEMA['quantiles']]
        forecasts=[]
        for pop in pops:
            for sex in sexes:
                df=lt.load(pop,sex,years=(1950,end),ages=(20,100))
                mx=df.pivot(index='age',columns='year',values='mx').loc[20:100,1950:end].to_numpy()
                assert mx.shape==(81,end-1949) and np.isfinite(mx).all() and mx.min()>0
                x=np.ascontiguousarray(np.log(mx+OFFSET),dtype=np.float32)
                with torch.inference_mode():
                    f,=pipe.predict([{'target':x}],prediction_length=15,batch_size=81,limit_prediction_length=True)
                assert f.shape==(81,len(qs),15)
                rates=np.exp(f[:,cols,:].cpu().numpy().astype('float64').transpose(0,2,1))-OFFSET
                assert np.isfinite(rates).all() and rates.min()>0
                audit.append(dict(stage=stage,pop=pop,sex=sex,start=1950,end=end,
                    sha256=hashlib.sha256(x.tobytes()).hexdigest(),crossed=int((np.diff(rates,axis=-1)<0).any(axis=-1).sum())))
                forecasts.append(rates)
        del pipe
        torch.cuda.empty_cache()
        values=np.stack(forecasts).reshape(-1,9)
        keys=expected_keys().to_frame(index=False)
        keys.year+=end-2004
        keys['pred_mx']=values[:,4]
        keys[SCHEMA['optional_quantiles']]=np.log(np.sort(values,axis=1))
        check=keys.copy()
        check.year+=2004-end
        validate(check)
        if stage=='validation':
            path=logs/'validation.csv'
        else:
            path=run/'evaluation/base/Chronos2_2005_2019/predictions.csv'
            path.parent.mkdir(parents=True)
        keys.to_csv(path,index=False)
        if stage=='refit':
            verify(path.parent)
        pd.DataFrame(audit).to_csv(logs/'attention.csv',index=False)
        save(logs/(stage+'.json'),dict(rows=len(keys),sha256=digest(path),peak_bytes=torch.cuda.max_memory_allocated()))
        print(stage,len(keys),digest(path),flush=True)
    print('PASS',run.name)

if __name__=='__main__':
    main()
