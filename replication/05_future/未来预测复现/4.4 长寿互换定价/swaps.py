from pathlib import Path
import numpy as np, pandas as pd, json, hashlib
from scipy.special import ndtr,ndtri
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
src=Path(__file__).resolve().parent
base=src/'结果'
base.mkdir(exist_ok=True)
source=src.parent/'4.2 蒙特卡洛模拟'
digest=hashlib.sha256((source/'predictions.csv').read_bytes()).hexdigest()
M=10000
years=np.arange(2020,2035)
k=np.arange(1,16)
B=1.03**(-k)
ages=[75,80,85]
lam=np.array([0.,-.10,-.15,-.20])
cols=[f'lambda={a:.2f}' for a in lam]
pop=pd.Series(json.loads((src/'人口权重_2020.json').read_text(encoding='utf8'))['population'])
weights=np.repeat(pop.to_numpy()/pop.sum()/2,2)
idx=pd.MultiIndex.from_product([pop.index,['female','male'],years],names=['pop','sex','year'])
def read(name):
 return pd.read_csv(src/name,float_precision='round_trip')
lc=read('LC_2020_2034.csv')
def align(df,x):
 a=df[df.year.between(2020,2034)&(df.age==x+df.year-2020)].set_index(idx.names,verify_integrity=True)
 if not a.index.sort_values().equals(idx.sort_values()):
  raise ValueError([(p,g,t,x+t-2020) for p,g,t in idx.difference(a.index)],a.index.difference(idx))
 a=a.loc[idx]
 assert np.isfinite(a.to_numpy()).all() and (a.pred_mx>0).all()
 return a
def inputs(x):
    rates=align(lc,x).pred_mx.to_numpy().reshape(34,15)
    ref=weights@np.exp(-rates.cumsum(axis=1))
    assert (np.diff(ref)<0).all()
    f=source/f'mx_{x}_{M}.npz'
    if not f.exists():
        raise FileNotFoundError(f'缺少 {f}，请先运行 4.2 的模拟死亡率.py')
    with np.load(f,allow_pickle=False) as data:
        if data['source_sha256'].item()!=digest or data['seed'].item()!=20261215:
            raise ValueError(f'{f} 的预测来源或种子不匹配')
        np.testing.assert_array_equal(data['pop'],pop.index.to_numpy())
        np.testing.assert_array_equal(data['sex'],['female','male'])
        np.testing.assert_array_equal(data['year'],years)
        np.testing.assert_array_equal(data['age'],x+k-1)
        mx=data['mx']
    assert mx.shape==(M,17,2,15) and np.isfinite(mx).all() and mx.min()>0
    # 每条路径先按国家、性别累计生存率，再构造 17 国组合指数。
    S=np.zeros((M,15))
    for i,m in enumerate(mx.reshape(M,34,15).transpose(1,0,2)):
        S+=weights[i]*np.exp(-m.cumsum(axis=1))
    return S,ref

u=np.arange(1,M)/M
G=np.vstack([np.zeros(4),ndtr(ndtri(u)[:,None]+lam),np.ones(4)])
G[:,0]=np.arange(M+1)/M
W=np.diff(G,axis=0)
assert W.min()>=0
np.testing.assert_allclose(W.sum(0),1,atol=1e-12,rtol=0)
np.testing.assert_allclose(W[:,0],1/M,atol=2e-16,rtol=0)
W[:,0]=1/M
def save(df,name):df.to_csv(base/(name+'.csv'),index=False,encoding='utf-8-sig')
save(pd.DataFrame(W,columns=cols).assign(rank=np.arange(1,M+1)),'Wang_weights')
tables=[[] for _ in range(7)]
result={}
checks={}
for x in ages:
 S,ref=inputs(x)
 assert S.shape==(10000,15) and 0<=S.min()<=S.max()<=1 and (np.diff(S,axis=1)<=0).all()
 mean=S.mean(0)
 sd=S.std(0,ddof=1)
 Q=np.sort(S,axis=0).T@W
 np.testing.assert_allclose(Q[:,0],mean,atol=1e-13,rtol=0)
 assert (np.diff(Q,axis=1)>0).all() and (np.diff(Q,axis=0)<0).all()
 cash=Q-ref[:,None]
 pv=cash*B[:,None]
 price=pv.cumsum(0)/B.cumsum()[:,None]
 premium=price-price[:,[0]]
 pct=np.divide(100*premium[:,1:],abs(price[:,[0]]),out=np.full((15,3),np.nan),where=abs(price[:,[0]])>=1e-4)
 audit=[]
 for n in k:
  for j,l in enumerate(lam):
   fixed=B[:n].sum()*price[n-1,j]
   floating=B[:n]@cash[:n,j]
   audit.append([x,n,l,fixed,floating,fixed-floating])
 assert np.max(np.abs(np.array(audit)[:,-1]))<1e-12
 checks[x]=dict(shape=S.shape,min_survival=S.min(),max_survival=S.max(),max_p_error=abs(mean-Q[:,0]).max(),max_abs_npv=np.max(np.abs(np.array(audit)[:,-1])))
 result[x]=(ref,mean,sd,Q,price*1e4,premium*1e4,S)
 annual=dict(初始年龄=x,年度=years,年初年龄=x+k-1,期次=k)
 tables[0].append(pd.DataFrame(dict(**annual,折现因子=B,LC参考生存率=ref)))
 tables[1].append(pd.DataFrame(dict(**annual,P平均生存率=mean,P标准差=sd)))
 for j,(values,labels) in enumerate([(Q,cols),(price*1e4,cols),(premium[:,1:]*1e4,cols[1:]),(pct,cols[1:])],2):
  head=annual if j==2 else dict(初始年龄=x,期限=k)
  tables[j].append(pd.DataFrame({**head,**dict(zip(labels,values.T))}))
 tables[6].append(pd.DataFrame(audit,columns=['初始年龄','期限','lambda','固定腿收入现值','浮动腿支出现值','发行方净现值']))

for rows,name in zip(tables,['01_LC参考生存率','02_模拟生存率','03_Wang生存率','04_固定支付_bp','05_风险溢价_bp','06_相对溢价_pct','07_现值核验']):
 save(pd.concat(rows),name)
(base/'checks.json').write_text(json.dumps(checks,indent=2))

