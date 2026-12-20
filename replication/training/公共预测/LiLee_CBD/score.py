from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import wilcoxon,t
from statsmodels.stats.multitest import multipletests
root=Path(__file__).resolve().parents[2]
A,B=[root/p for p in ['2004人口加权','17国等权']]
sys.path.insert(0,str(A))
from 实验代码.verify import expected_keys,SCHEMA
from 实验数据 import lifetables as lt
K=expected_keys()
P=SCHEMA['population_codes']
Y=pd.concat([lt.load(sex=s,years=(2005,2019),ages=(20,100)) for s in SCHEMA['sex']]).set_index(K.names).mx.reindex(K).to_numpy()
assert len(Y)==41310 and np.all(Y>0)
W={}
for p,key in [(A,'2004'),(B,'equal')]:
 pop=json.loads((p/'实验配置/weights.json').read_text(encoding='utf8'))
 W[key]=np.array([pop[c] for c in P])/sum(pop.values())
main='tf ts ch simple cdf mt qlc lc rh perfect dcf lilee cbd'.split()
zero='tf0 ts0 ch0'.split()
compare=main+zero
models=compare
def prices(mx):
 j=np.arange(15)
 a=mx.reshape(17,2,81,15)
 s=np.exp(-np.cumsum(a[:,:,np.arange(0,61,10)[:,None]+j,j],axis=-1))
 v=1.03**(-1.-j)
 return np.concatenate([np.cumsum(s[:,:,4:]*v,-1),np.cumsum(-np.diff(s[:,:,:3],axis=-1,prepend=1)*v,-1)*10000],axis=2)
def dm(x):
 e=x-x.mean()
 v=(e@e+2*sum((1-j/3)*(e[j:]@e[:-j]) for j in [1,2]))/15
 h=x.mean()/np.sqrt(v/15)*np.sqrt(14/15)
 return h,2*t.sf(abs(h),14)
def run(p,primary):
 version=p/'结果/GroupCal_v1'
 prior=version/('seed42_20261218_154852' if p==A else 'seed42_20261218_160052')
 sources=pd.read_csv(prior/'sources.csv').set_index('id').forecast.to_dict()
 out=version/'主实验_13模型'
 out.mkdir()
 def save(d,n):d.to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig')
 r=p/'实验记录'
 rows=[];D={};files=[];local=[];missing=[]
 for k in models:
  f=root/sources[k] if k in sources else root/'公共预测'/(k+'.csv')
  raw=prior/'raw_log_quantiles.npy' if k=='tf' else (f.parents[1]/'raw.npy' if k=='qlc' else None)
  files.append([k,str(f.relative_to(root))])
  d=pd.read_csv(f,float_precision='round_trip').set_index(K.names,verify_integrity=True).loc[K]
  mx=d.pred_mx.to_numpy()
  assert len(mx)==41310 and np.all(np.isfinite(mx)&(mx>0)),k
  e=np.log(mx)-np.log(Y)
  losses=dict(APE=100*abs(mx/Y-1),Log_MSE=e**2)
  cross=np.full(17,np.nan)
  if 'log_q10' in d:
   q=d[SCHEMA['optional_quantiles']].to_numpy()
   u=np.log(Y[:,None])-q
   tau=np.arange(1,10)/10
   assert np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all(),k
   losses['Log_Pinball']=np.maximum(tau*u,(tau-1)*u).mean(1)
   if raw:
    z=np.load(raw).reshape(-1,9)
    np.testing.assert_allclose(np.sort(z,axis=1),q,rtol=1e-10,atol=1e-10)
    cross=100*(np.diff(z,axis=1)<0).any(1).reshape(17,-1).mean(1)
  D[k]={n:x.reshape(17,2,81,15).mean(2) for n,x in losses.items()}
  cost=((prices(mx)-prices(Y))**2).mean((1,3))
  for weight,w in W.items():
   v={n:w@x.mean((1,2)) for n,x in D[k].items()}
   c=w@cost
   rows.append([k,names.get(k,'TimesFM seed '+k),weight,v['APE'],np.sqrt(v['Log_MSE']),v.get('Log_Pinball'),w@cross,*np.sqrt(c),np.sqrt(c[:3].mean()),np.sqrt(c[3:].mean())])
 met=['MAPE_pct','Log_RMSE','Log_Pinball']
 pr=['Annuity','TermLife']
 a=pd.DataFrame(rows,columns=['id','model','weights',*met,'cross_pct','A60','A70','A80','L20','L30','L40',*pr])
 save(a,'all_metrics');save(pd.DataFrame(files,columns=['id','forecast']),'sources')
 print(p.name,'remaining',missing,flush=True)
 for no,ids in [(2,zero+main[3:]),(3,main),(8,main),(9,main),(10,main)]:
  weight='equal' if no==8 else primary
  v=a[a.weights==weight].set_index('id').loc[ids].reset_index()
  cols={7:met+['cross_pct'],8:met+pr,9:['A60','A70','A80','Annuity'],10:['L20','L30','L40','TermLife']}.get(no,met)
  if no==6:v['model']=['前两层 r8','前三层 r4','前两层 r4']
  if no==7:v['model']=['MAPE','Pinball','MAPE + Pinball','MAPE + Pinball + monotone']
  v=v[['id','model','weights',*cols]]
  if no in [2,3,8,9,10]:
   for c in cols:v[c+'_rank']=v[c].rank(method='min')
   v=v.sort_values(cols[-1] if no>=9 else cols[0])
  assert len(v)==13
  old=pd.read_csv(prior/f'T{no:02d}.csv').set_index('id')
  np.testing.assert_allclose(v.set_index('id').loc[old.index,cols],old[cols],atol=1e-12,rtol=1e-12,equal_nan=True)
  save(v,f'T{no:02d}')
 tests=[];annual=[]
 for metric in D['tf']:
  block={k:D[k][metric] for k in compare if metric in D[k]}
  for k,x in block.items():
   for level,units,values in [(17,P,x.mean((1,2))),(34,[c+'_'+s for c in P for s in SCHEMA['sex']],x.mean(2).ravel())]:
    for unit,val in zip(units,values):local.append([k,metric,level,unit,np.sqrt(val) if metric=='Log_MSE' else val])
   if k=='tf':continue
   diff=block['tf']-x
   one=diff.mean((1,2));two=diff.mean(2).ravel()
   z=[metric,k,names[k],sum(one<0),sum(two<0)]
   for u in (one,two):z.extend(wilcoxon(u,method='exact',alternative='two-sided'))
   for wt,w in W.items():
    series=w@diff.mean(1)
    annual.append([metric,k,wt,*series])
    z.extend(dm(series))
   tests.append(z)
 cols=['Wilcoxon17','Wilcoxon34','DM2004','DMequal']
 df=pd.DataFrame(tests,columns=['loss','id','model','wins17','wins34']+[c+s for c in cols for s in ['_stat','_p']])
 assert len(df)==37
 for c in cols:
  pv=c+'_p'
  for method,suf in [('holm','holm'),('fdr_bh','BH')]:
   df[c+'_'+suf]=df.groupby('loss')[pv].transform(lambda x:multipletests(x,method=method)[1])
  df[c+'_holm37']=multipletests(df[pv],method='holm')[1]
 save(df,'A4_tests')
 save(pd.DataFrame(annual,columns=['loss','id','weights',*range(2005,2020)]),'annual_differences')
 save(pd.DataFrame(local,columns=['id','loss','groups','unit','score']),'local_scores')
 sums=[]
 for n,v in [*df.groupby('loss'),('Total',df)]:
  for method in ['p','holm','holm37','BH']:
   sums.append([n,method,len(v),v.wins17.min(),v.wins17.max(),v.wins34.min(),v.wins34.max(),*[(v[c+'_'+method]<.05).sum() for c in cols]])
 save(pd.DataFrame(sums,columns=['loss','method','n','min17','max17','min34','max34',*cols]),'A4_panel_B')
names=dict(lilee='Li-Lee',cbd='CBD',tf='TimesFM 3.0-Finetune',ch='Chronos-2-Finetune',ts='Timestral-Finetune',simple='simpleNN',mt='MT3w',cdf='CDF Transformation',qlc='QLC-NNJC',perfect='Perfect',dcf='Deaths Curve Framework',lc='LC',rh='RH',tf0='TimesFM 3.0',ts0='Timestral',ch0='Chronos-2',last='后两层',ends='首尾各一层',four='首尾各两层',full='全层',front='前两层',plain='无提示',shared='共享提示',prompt='人口学提示',rank8='前两层 r8',front3='前三层 r4',mape='MAPE',pin='Pinball')
run(A,'2004');run(B,'equal')


