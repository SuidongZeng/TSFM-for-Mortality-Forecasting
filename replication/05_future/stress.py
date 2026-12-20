from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.special import ndtri
from persistent import simulate_scores
j=Path(__file__).parent
p=j/'未来预测复现'
r=p/'4.4 长寿互换定价/结果'
w=pd.Series(json.loads((j/'人口权重_2020.json').read_text(encoding='utf-8-sig'))['population'])
w/=w.sum()
ref=pd.read_csv(r/'01_LC参考生存率.csv')
W=pd.read_csv(r/'Wang_weights.csv',float_precision='round_trip').iloc[:,0:4]
if 'rank' in W: W=pd.read_csv(r/'Wang_weights.csv').drop(columns='rank')
P=pd.read_csv(j/'predictions.csv',float_precision='round_trip')
grid=ndtri(np.arange(1,10)/10)
B=1.03**(-np.arange(1,16))
pars=pd.read_csv(j/'joint_parameters.csv',float_precision='round_trip').iloc[0]
T=np.eye(15)*(1-pars.persistent)+pars.persistent
A=pars.AR_matched**np.abs(np.subtract.outer(np.arange(15),np.arange(15)))
M=np.linalg.solve(np.linalg.cholesky(T).T,np.linalg.cholesky(A).T)
np.testing.assert_allclose(M.T@T@M,A,atol=1e-12)
rows=[]
for seed in range(20261215,20261220):
 Z=simulate_scores(seed=seed)
 for method in (['base','tail','matched'] if seed==20261215 else ['base','tail']):
  z=(Z@M if method=='matched' else Z).reshape(10000,-1)
  for x in [75,80,85]:
   idx=pd.MultiIndex.from_product([w.index,['female','male'],range(2020,2035)],names=['pop','sex','year'])
   q=P[P.age==P.year-2020+x].set_index(idx.names).loc[idx].iloc[:,-9:].to_numpy()
   mx=np.empty_like(z)
   for i,y in enumerate(q):
    u=z[:,i]
    a,b=(4,4) if method=='tail' else (1,7)
    mx[:,i]=np.exp(np.interp(u,grid,y)+np.minimum(u-grid[0],0)*(y[a]-y[0])/(grid[a]-grid[0])+np.maximum(u-grid[-1],0)*(y[-1]-y[b])/(grid[-1]-grid[b]))
   S=np.average(np.exp(-mx.reshape(-1,17,2,15).cumsum(-1)).mean(2),axis=1,weights=w)
   V=(S-ref.loc[ref.初始年龄==x,'LC参考生存率'].values)@B*10000
   es=np.sort(V)[-100:].mean()
   prem=(B@(np.sort(S,axis=0).T@W.to_numpy()-S.mean(0)[:,None]))*10000/B.sum()
   rows.append([seed,method,x,V.mean(),V.std(),es,es-V.mean(),(B@S.std(0))*10000/V.std(),*prem[1:],prem[-1]*B.sum()/(es-V.mean())])
 print(seed,flush=True)
d=pd.DataFrame(rows,columns='seed method age mean sd es excess R p10 p15 p20 loading20'.split())
d.to_csv(j/'sensitivity.csv',index=False)
main=d.query("method=='base' and seed==20261215")
check=pd.read_csv(j/'再保险风险_Wang报价/等价加载_15年.csv').query('Wang参数==-0.20')
np.testing.assert_allclose(main[['es','loading20']],check[['ES99万元','B尾部系数']],atol=1e-9)
print(d.head(9).round(5).to_string(index=False))
