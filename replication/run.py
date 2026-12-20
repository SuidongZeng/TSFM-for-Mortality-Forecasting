"""Offline table reconstruction. Does not train models or compile the paper."""
import argparse, json, os, shutil, subprocess, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
P=Path(__file__).resolve().parent
A=P/'training/2004人口加权'
sys.path.insert(0,str(A))
from 实验数据 import lifetables as lt
from 实验代码.verify import expected_keys
K=expected_keys()
C=K.get_level_values('pop').unique()
def weights(year):
    f=A/'实验配置'/('weights.json' if year==2004 else '人口权重_2020.json')
    v=json.loads(f.read_text(encoding='utf-8-sig'))
    w=pd.Series(v.get('population',v)).loc[C].astype(float)
    return w/w.sum()
def save(d,name):
    d.to_csv(O/(name+'.csv'),encoding='utf-8-sig',index=False)
def data():
    import matplotlib.pyplot as plt
    d=lt.load(years=(1950,2023),ages=(60,100))
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
    for ax,s in zip(axes,['male','female','both']):
        a=d[d.sex==s].pivot(index=['year','age'],columns='pop',values='mx')
        for y,c in zip(range(1950,2011,10),plt.cm.YlOrRd(np.linspace(.32,.97,7))):
            z=np.log(a.loc[y,C])@weights(2020)
            ax.plot(z.index,z,color=c,label=str(y))
        ax.set(title=s.capitalize(),xlabel='Age')
    axes[0].set_ylabel('Weighted mean log mortality rate')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=7,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1));fig.savefig(O/'Fig2_1.pdf')
    a=d.query('year>=2010 and sex=="both"').groupby(['year','pop']).mx.mean().unstack()
    a=a[['ITA','USA','ESP','BEL','CHE']]
    z=100*(a/a.loc[2019]-1)
    save(z.reset_index(),'Fig2_2')
    ax=z.plot(figsize=(8,4),marker='o')
    ax.axhline(0,color='gray',ls='--');ax.axvspan(2019.5,2022.5,color='orange',alpha=.15)
    ax.set(xlabel='Year',ylabel='Change relative to 2019 (%)')
    ax.figure.savefig(O/'Fig2_2.pdf',bbox_inches='tight')
    shutil.copy(P.parent/'figures/Fig3_1.pdf',O)

def premiums(x):
    t=np.arange(15); v=1.03**(-1.-t)
    m=x.reshape(17,2,81,15)[:,:,np.arange(0,61,10)[:,None]+t,t]
    s=np.exp(-np.cumsum(m,axis=-1))
    return np.stack([(s[:,:,4:]*v).cumsum(-1),
                     (-np.diff(s[:,:,:3],axis=-1,prepend=1)*10000*v).cumsum(-1)])
F=['APE','LogMSE','LogPinball','AnnuityMSE','TermLifeMSE']
M=['MAPE_pct','Log_RMSE','Log_Pinball','ACE_pp','Annuity','TermLife']
def score(path,y,w):
    d=pd.read_csv(path,float_precision='round_trip').set_index(list(K.names),verify_integrity=True).loc[K]
    m=d.pred_mx.to_numpy()
    e=((premiums(m)-premiums(y))**2).mean((2,4))
    def avg(a):return a.reshape(17,-1).mean(1)
    pin=np.full(17,np.nan); ace=np.nan
    if 'log_q10' in d:
        q=d[['log_q'+str(j*10) for j in range(1,10)]].to_numpy()
        u=np.log(y[:,None])-q
        t=np.arange(1,10)/10
        pin=avg(np.maximum(t*u,(t-1)*u))
        cov=100*w@((u[:,:4]>=0)&(u[:,8:4:-1]<=0)).reshape(17,-1,4).mean(1)
        ace=np.abs(cov-[80,60,40,20]).mean()
    L=np.stack([avg(100*np.abs(m/y-1)),avg((np.log(m)-np.log(y))**2),pin,*e.mean(-1)],1)
    a,b,c,h,i=w@L
    return pd.DataFrame(L,index=C,columns=F),[a,np.sqrt(b),c,ace,np.sqrt(h),np.sqrt(i),*np.sqrt(w@e).ravel()]
def tests(loss,names):
    rows=[]
    for k in F:
        family=[]
        for i,d in loss.items():
            diff=loss['tf'][k]-d[k]
            if i=='tf' or diff.isna().all():continue
            assert np.isfinite(diff).all()
            ranks=diff[diff!=0].abs().rank()
            direction=np.sign(ranks[diff.loc[ranks.index]<0].sum()-ranks[diff.loc[ranks.index]>0].sum())
            p=wilcoxon(diff,alternative='two-sided',method='exact').pvalue if len(ranks) else 1.
            family.append([names[i],k,(diff<0).sum(),p,direction])
        for row,adj in zip(family,multipletests([r[3] for r in family],method='holm')[1]):
            rows.append(row+[adj,len(family)])
    t=pd.DataFrame(rows,columns=['model','metric','wins','raw_p','direction','holm','family'])
    save(t,'paired_detail')
    t['cell']=[str(n)+' ('+('<0.001' if p<.001 else f'{p:.3f}')+')' for n,p in zip(t.wins,t.holm)]
    z=t.pivot(index='model',columns='metric',values='cell').loc[t.model.unique(),F].fillna('—')
    z.loc['Significant wins']=[f'{((g.holm<.05)&(g.direction>0)).sum()}/{len(g)}' for g in [t[t.metric==k] for k in F]]
    save(z.reset_index(),'T07')
def windows(main):
    a=(P/'windows/window_scores.md').read_text(encoding='utf-8-sig')
    groups=[]
    for block in a.split('### ')[1:]:
        rows=[[s.strip().replace('**','') for s in line.strip().strip('|').split('|')] for line in block.splitlines() if line.startswith('|')]
        if len(rows)>=15 and len(rows[0])==7:
            groups.append(pd.DataFrame(rows[2:15],columns=['model']+M).set_index('model').replace('—',np.nan).astype(float))
    assert len(groups)>=2
    result=pd.DataFrame(index=pd.Index(M,name='metric'))
    for year,z in zip(['2000-2009','2005-2019','2010-2019'],[groups[0],main,groups[1]]):
        save(z.reset_index(),'comparison_'+year)
        result[year]=z.loc['TimesFM 3.0-Finetune']
        result[year+'_rank']=z.rank(method='min').loc['TimesFM 3.0-Finetune'].astype(int)
    save(result.reset_index(),'T09')
def historical():
    y=lt.load(years=(2005,2019),ages=(20,100)).set_index(list(K.names)).loc[K].mx.to_numpy()
    names=pd.read_csv(P/'reference/population/all_metrics.csv').drop_duplicates('id').set_index('id').model.to_dict()
    names.update(tf0='TimesFM 3.0-Zero-Shot',ts0='Timestral-Zero-Shot',ch0='Chronos-2-Zero-Shot')
    paths={i:P/'inputs/population'/(i+'.csv') for i in names}
    for group in ['population','equal']:
        w=weights(2004).to_numpy() if group=='population' else np.ones(17)/17
        loss={}; scores={}
        for i,path in paths.items():
            if group=='equal':
                if i.endswith('0'):continue
                if i in ('tf','ts','ch','simple','qlc'):path=P/'inputs/equal'/path.name
            loss[i],scores[i]=score(path,y,w)
        save(pd.concat(loss,names=['id','country']).reset_index(),group+'_country')
        s=pd.DataFrame.from_dict(scores,orient='index',columns=M+['A60','A70','A80','L20','L30','L40']).rename(index=names).rename_axis('model')
        if group=='equal':
            z=s[M[:3]+M[4:]]
            save(z.join(z.rank(method='min').add_suffix('_rank')).sort_values('MAPE_pct').reset_index(),'T08')
            continue
        save(s[M[:4]].sort_values('MAPE_pct').reset_index(),'T02')
        for table in ['T03','T04']:shutil.copy(P/'reference'/(table+'.csv'),O)
        for table,cols in [('T05',['A60','A70','A80','Annuity']),('T06',['L20','L30','L40','TermLife'])]:
            z=s[cols].sort_values(cols[-1]).reset_index()
            z.insert(0,'Rank',z[cols[-1]].rank(method='min').astype(int));save(z,table)
        tests({i:loss[i] for i in sorted(loss,key=lambda k:s.loc[names[k],'MAPE_pct'])},names)
        bands=[]
        for i in ['lc','lilee','rh','cbd','tf']:
            r=s.loc[names[i]]
            v=score(P/'inputs/rolling'/paths[i].name,y,w)[1] if i!='tf' else scores[i]
            bands.append([names[i],r.Log_Pinball,v[2],r.ACE_pp,v[3]])
        save(pd.DataFrame(bands,columns=['model','Gaussian_pin','Rolling_pin','Gaussian_ACE','Rolling_ACE']),'A04')
        windows(s.loc[[n for i,n in names.items() if not i.endswith('0')],M])
def future():
    j=O/'work'
    shutil.copytree(P/'05_future',j)
    (j/'paper').mkdir(exist_ok=True);(j/'重训/预测').mkdir(parents=True,exist_ok=True)
    for file in ['estimate.py','joint.py','persistent.py','price.py']:
        subprocess.run([sys.executable,'-B',file],cwd=j,env=dict(os.environ,PKG=str(P)),check=True)
    export(j)
def export(j):
    z=pd.read_csv(j/'joint_summary.csv').query('horizon==15')
    z['coverage']*=100
    def sub(level):return z[z.level==level].set_index('model')
    save(sub('pair')[['coverage','width','score']].join(sub('basket')[['coverage','score']],rsuffix='_basket').loc[['iid','AR','AR_matched','constant']].reset_index(),'T10')
    for k,n in [('T11','定期寿险'),('T12','生存年金')]:
        a=pd.read_csv(next(j.rglob(n+'.csv')))
        save(a[(a.性别=='男女等权')&(a.国家!='17国人口加权')].iloc[:,:6],k)
    a=pd.read_csv(next(j.rglob('04_固定支付_bp.csv'))).query('期限==15').copy()
    for c in a.columns[3:]:a['premium_'+c]=a[c]-a['lambda=0.00']
    save(a,'T13')
    a=pd.read_csv(next(j.rglob('等价加载_15年.csv')))
    save(a.groupby('Wang参数',sort=False)[['A标准差系数','B尾部系数']].mean().reset_index(),'T14')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['data','historical','future','archived5','all'])
    stage=parser.parse_args().stage
    O=P.parent/'output'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    O.mkdir(parents=True)
    os.environ['MPLCONFIGDIR']=str(O/'mpl')
    print(O,flush=True)
    if stage in ('data','all'):data()
    if stage in ('historical','all'):historical()
    if stage in ('future','all'):future()
    if stage=='archived5':export(P/'reference/future')

