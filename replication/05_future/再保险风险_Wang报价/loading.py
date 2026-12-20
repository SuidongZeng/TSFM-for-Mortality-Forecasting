from pathlib import Path
import numpy as np,pandas as pd,json
o=Path(__file__).resolve().parent
p=o.parent/'未来预测复现'
a=p/'4.2 蒙特卡洛模拟'
b=p/'4.4 长寿互换定价'
w=pd.Series(json.loads((b/'人口权重_2020.json').read_text(encoding='utf-8-sig'))['population'])
w/=w.sum()
read=lambda f:pd.read_csv(b/'结果'/f,float_precision='round_trip')
ref=read('01_LC参考生存率.csv')
price=read('04_固定支付_bp.csv')
v=1.03**(-np.arange(1,16))
rows=[]
for age in (75,80,85):
 with np.load(a/f'mx_{age}_10000.npz') as d:
  assert list(d['pop'])==list(w.index) and list(d['sex'])==['female','male']
  np.testing.assert_array_equal(d['age'],age+np.arange(15))
  np.testing.assert_array_equal(d['year'],2020+np.arange(15))
  S=np.average(np.exp(-d['mx'].cumsum(axis=-1)).mean(axis=2),axis=1,weights=w)
 assert S.shape==(10000,15)
 r=ref[ref.初始年龄==age].sort_values('期次')
 np.testing.assert_allclose(r.折现因子,v)
 # 每条路径浮动腿相对 LC 的净赔付现值，尚未扣除固定收入，单位万元，名义本金1亿元。
 V=np.cumsum((S-r.LC参考生存率.to_numpy())*v*10000,axis=1)
 for n in range(1,16):
  X=V[:,n-1]
  mu=X.mean()
  sd=X.std(ddof=0)
  es=np.sort(X)[-100:].mean()
  ann=v[:n].sum()
  quotes=price[(price.初始年龄==age)&(price.期限==n)].iloc[0,2:]
  assert abs(quotes.iloc[0]*ann-mu)<1e-8 and es>mu and sd>0
  for tag,bp in quotes.items():
   extra=(bp-quotes.iloc[0])*ann
   A=extra/sd
   B=extra/(es-mu)
   np.testing.assert_allclose([(mu+A*sd)/ann,(mu+B*(es-mu))/ann],bp,rtol=0,atol=1e-9)
   rows.append([age,n,float(tag.split('=')[1]),bp,ann,mu,sd,es,es-mu,extra,bp*ann,A,B])
df=pd.DataFrame(rows,columns=['年龄','期限','Wang参数','年度固定支付bp','折现因子和','平均赔付万元','标准差万元','ES99万元','ES99减均值万元','风险加载现值万元','Wang固定腿现值万元','A标准差系数','B尾部系数'])
df.to_csv(o/'等价加载_全期限.csv',encoding='utf-8-sig',index=False)
t=df[df.期限==15]
t.to_csv(o/'等价加载_15年.csv',encoding='utf-8-sig',index=False)
print(t.round(6).to_string(index=False))
print(t.groupby('Wang参数')[['A标准差系数','B尾部系数']].mean())
