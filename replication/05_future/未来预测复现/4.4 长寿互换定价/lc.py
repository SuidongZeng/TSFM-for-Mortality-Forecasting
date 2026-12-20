from pathlib import Path
import sys
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parents[1]))
from 实验代码.lc_rh import lc,forecast,lt,POPS,SEX
import pandas as pd,numpy as np,json,hashlib
w=pd.Series(json.loads((p/'人口权重_2020.json').read_text(encoding='utf-8-sig'))['population'])
w/=w.sum()
def fit(end):
 points=[]
 for c in POPS:
  for g in SEX:
   y=lt.load(c,g,years=(1950,end),ages=(20,100)).pivot(index='year',columns='age',values='mx').to_numpy()
   assert y.shape==(end-1949,81) and (y>0).all()
   points.append(forecast(*lc(np.log(y)),None)[0])
 df=pd.MultiIndex.from_product([POPS,SEX,range(20,101),range(end+1,end+16)],names=['pop','sex','age','year']).to_frame(index=False)
 df['pred_mx']=np.stack(points).ravel()
 assert np.isfinite(df.pred_mx).all() and df.pred_mx.gt(0).all()
 return df
future=fit(2019)
future.to_csv(p/'LC_2020_2034.csv',index=False)
