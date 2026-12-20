"""Historical TimesFM zero shot. Use python -m 实验代码.paper_tf_zero."""
import json,os
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from .native_core import load
from .demo_train import sample,panel
from .verify import expected_keys,SCHEMA,validate

def main():
    A=Path(__file__).resolve().parents[1]
    root=A/'实验记录/20261218_105008_204963_tf'
    cfg=json.loads((root/'config.json').read_text(encoding='utf8'))
    base=json.loads((root/'run.json').read_text(encoding='utf8'))['base']
    base['runtime']=os.environ.get('TIMESFM_RUNTIME',base['runtime'])
    net=load(base)
    hist=panel(cfg,2004)
    rows=[]
    with torch.no_grad():
        for pop in SCHEMA['population_codes']:
            for sex in SCHEMA['sex']:
                x,_=sample(hist[pop,sex],2004)
                rows.append(net.decode(x,horizon=15)[0].double().cpu().numpy())
    q=np.sort(np.stack(rows).reshape(-1,9),axis=1)
    frame=expected_keys().to_frame(index=False)
    frame['pred_mx']=np.exp(q[:,4])
    frame[SCHEMA['optional_quantiles']]=q
    validate(frame)
    dest=A/'实验记录'/datetime.now().strftime('tf_zero_%Y%m%d_%H%M%S_%f')
    dest.mkdir()
    frame.to_csv(dest/'predictions.csv',index=False,mode='x')
if __name__=='__main__':main()

