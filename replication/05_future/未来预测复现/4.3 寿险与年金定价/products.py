from pathlib import Path
import pandas as pd,numpy as np,json
import hashlib
p=Path(__file__).resolve().parent
o=p/"结果"
o.mkdir(exist_ok=True)
w=pd.Series(json.loads((p/'人口权重_2020.json').read_text(encoding='utf-8-sig'))['population'])
weights=np.repeat(w.to_numpy()/w.sum()/2,2)
keys=['pop','sex','year']
idx=pd.MultiIndex.from_product([w.index,['female','male'],range(2020,2035)],names=keys)
def get(f,x):
 d=pd.read_csv(f,float_precision='round_trip')
 d=d[d.age==x+d.year-2020].set_index(keys,verify_integrity=True).loc[idx]
 assert len(d)==510 and np.isfinite(d.to_numpy()).all()
 return d
v=1.03**(-np.arange(1,16))
source=p.parent/'4.2 蒙特卡洛模拟'
digest=hashlib.sha256((p/'predictions.csv').read_bytes()).hexdigest()
def price_paths(age,life):
    f=source/f'mx_{age}_10000.npz'
    if not f.exists():
        raise FileNotFoundError(f'请先运行 4.2 的模拟死亡率.py，缺少 {f}')
    with np.load(f,allow_pickle=False) as data:
        if data['source_sha256'].item()!=digest or data['seed'].item()!=20261215:
            raise ValueError(f'{f} 的输入预测或种子不匹配')
        np.testing.assert_array_equal(data['pop'],w.index.to_numpy())
        np.testing.assert_array_equal(data['sex'],['female','male'])
        np.testing.assert_array_equal(data['year'],np.arange(2020,2035))
        np.testing.assert_array_equal(data['age'],np.arange(age,age+15))
        m=data['mx']
    assert m.shape==(10000,17,2,15) and np.isfinite(m).all() and (m>0).all()
    surv=np.exp(-np.cumsum(m.reshape(10000,34,15),axis=2))
    payment=-10000*np.diff(surv,axis=2,prepend=1.) if life else surv
    prices=(payment@v).T
    assert (prices>0).all() and (prices<(10000 if life else v.sum())).all()
    return prices

for life,product,ages in [(True,'定期寿险',[20,30,40]),(False,'生存年金',[60,70,80])]:
 rows=[]
 for x in ages:
  d=get(p/'predictions.csv',x)
  q=d.filter(regex='^log_q').to_numpy().reshape(34,15,9)
  assert (np.diff(q,axis=2)>=0).all()
  np.testing.assert_allclose(np.exp(q[:,:,4]).ravel(),d.pred_mx)
  m=d.pred_mx.to_numpy().reshape(34,15)
  surv=np.exp(-m.cumsum(1))
  point=(10000*(np.column_stack([np.ones(34),surv[:,:-1]])-surv) if life else surv)@v
  backward=np.zeros(34)
  for t in reversed(range(15)):
   prob=np.exp(-m[:,t])
   backward=(prob*backward+(10000*(1-prob) if life else prob))/1.03
  np.testing.assert_allclose(point,backward,rtol=1e-11)
  paths=price_paths(x,life)
  for i,country in enumerate([*w.index,'17国人口加权']):
   for j,sex in enumerate(['女性','男性','男女等权']):
    wt=weights.copy()
    if i<17:wt[np.arange(34)//2!=i]=0
    if j<2:wt[np.arange(34)%2!=j]=0
    wt/=wt.sum()
    price=wt@point
    dist=wt@paths
    lo,med,hi=np.quantile(dist,[.05,.5,.95])
    rows.append([country,sex,x,price,lo,hi,dist.mean(),med])
    if i==17:print(product,sex,x,*[round(y,5) for y in (price,lo,hi,dist.mean())],flush=True)
 df=pd.DataFrame(rows,columns=['国家','性别','投保年龄','点预测趸缴纯保费','90%预测下限','90%预测上限','路径均值','路径中位数'])
 assert len(df)==162 and not df.isna().any().any()
 df.to_csv(o/(product+'.csv'),index=False,encoding='utf-8-sig')
