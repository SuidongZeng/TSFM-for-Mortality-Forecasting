import json,sys,hashlib,shutil
from datetime import datetime
from pathlib import Path
import numpy as np
from 实验代码.verify import SCHEMA,expected_keys,verify
from 实验数据 import lifetables as lt
root=Path(__file__).resolve().parents[1]
meta=dict(base=dict(source=sys.argv[1],weights=sys.argv[2],sha256='1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa'),excluded_pops=list(lt.EXCLUDED_POPS))
base=meta['base']
assert list(lt.EXCLUDED_POPS)==meta['excluded_pops']
sys.path.insert(0,str(Path(base['source'])/'src'))
from timestral import TimestralForecaster
assert hashlib.sha256((Path(base['weights'])/'model.safetensors').read_bytes()).hexdigest()==base['sha256']
f=TimestralForecaster.from_pretrained(Path(base['weights']),device='cuda',local_files_only=True)
idx=[f.quantile_levels.index(q) for q in SCHEMA['quantiles']]
p=[]
for c in SCHEMA['population_codes']:
 for sex in SCHEMA['sex']:
    x=lt.load(c,sex,years=(1950,2004),ages=(20,100)).pivot(index='age',columns='year',values='mx').to_numpy()
    assert x.shape==(81,55) and (x>0).all()
    p.append(f.forecast(np.ascontiguousarray(np.log(x)[None],dtype='float32'),prediction_length=15).quantiles[0,...,idx].double().cpu().numpy())
a=np.stack(p).reshape(-1,9)
d=expected_keys().to_frame(index=False)
d['pred_mx']=np.exp(a[:,4])
d[SCHEMA['optional_quantiles']]=a
meta['run']=datetime.now().strftime('%Y%m%d_%H%M%S')+'_Timestral_Native'
r=root/'实验记录'/meta['run']
out=r/'evaluation/base/Timestral_Native_2005_2019'
out.mkdir(parents=True)
(r/'run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
(r/'config.json').write_text(json.dumps(dict(history=[1950,2004],schema=SCHEMA,point='median',frozen=True),indent=2),encoding='utf8')
shutil.copyfile(__file__,r/'native.py')
d.to_csv(out/'predictions.csv',index=False)
verify(out)

print(r)
