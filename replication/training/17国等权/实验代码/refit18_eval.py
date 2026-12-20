"""Generate annual_v2 predictions from the fixed-step refit adapter."""
import sys,json,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from safetensors.torch import load_file
from .ara_io import read,setup,attach
from .baseline import predict
from .native_demography import window
from .demo_train import panel,sample
from .evaluate import evaluate

def export(run):
    best=read(run/'logs/selection.json')
    rec=read(run/'run.json')
    cfg=read(run/'config.json')
    weights=run/'weights/final'
    meta=read(weights/'config.json')
    assert meta==dict(cfg,epoch=best['epoch'],base_sha256=rec['base']['weights_sha256'])
    assert rec['excluded_pops']==cfg['excluded_pops']
    net,pool=setup(rec['base'],cfg)
    mods=attach(net,cfg,pool)
    path=weights/'adapter.safetensors'
    mods.load_state_dict(load_file(str(path)))
    mods.eval()
    out=run/'logs/prediction/final'/cfg['protocol']
    rows,raw=[],[]
    for (p,g),d in panel(cfg,2004).items():
        x,n=sample(d,2004)
        with window(net,mods,x.size(-1),cfg['population_codes'].index(p),int(g=='female')):
            z,trace=predict(net,x[0].cpu().numpy(),int(cfg.get('covariates',{}).get('mode') in ('Prompt','SharedPrompt')))
        raw.append(z)
        rows.append(dict(pop=p,sex=g,start=1950,end=2004,imputed=n,**trace))
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(out/'attention.csv',index=False)
    np.save(out/'raw_log_quantiles.npy',np.stack(raw))
    cfg.update(adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),epoch=best['epoch'])
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    for name in ['refit18_eval','baseline','evaluate','verify']:
        shutil.copyfile(Path(__file__).with_name(name+'.py'),out/(name+'.py'))
    print(evaluate(out))

if __name__=='__main__':
    export(Path(sys.argv[1]))
