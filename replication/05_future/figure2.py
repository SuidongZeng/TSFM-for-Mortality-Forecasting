from pathlib import Path
import numpy as np,pandas as pd,json,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
p=Path(__file__).resolve().parent

from 实验代码.lc_rh import lc,forecast,lt
root=p/'未来预测复现'
f=root/'4.4 长寿互换定价'
d=pd.read_csv(f/'结果/04_固定支付_bp.csv')
pop=json.loads((f/'人口权重_2020.json').read_text(encoding='utf-8-sig'))['population']
w=np.repeat(list(pop.values()),2).astype(float);w/=w.sum()
years=np.arange(2020,2035)
sex=['female','male']
hist=pd.concat([lt.load(sex=g,years=(1950,2019),ages=(20,100)) for g in sex])
ref=pd.read_csv(f/'LC_2020_2034.csv').set_index(['pop','sex','age','year'],verify_integrity=True)
fits=[]
for c in pop:
 for g in sex:
  y=hist[(hist['pop']==c)&(hist.sex==g)].pivot(index='year',columns='age',values='mx').to_numpy()
  assert y.shape==(70,81)
  pt,par=forecast(*lc(np.log(y)),None)
  change=np.diff(par['k'])
  fits.append((c,g,pt,np.array(par['b']),change-change.mean()))
# Resample whole yearly innovation vectors, keeping all country/sex pairs aligned.
draw=np.random.default_rng(20261215).integers(0,69,size=(10000,15))
def aggregate(mx):
 s=np.exp(-np.cumsum(mx,axis=-1))
 return np.einsum('ijt,j->it',s,w)
def rates(s):
 return -np.diff(np.log(s),axis=1,prepend=0)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bbc9d5','text.color':'#20364b','axes.labelcolor':'#20364b','xtick.color':'#435970','ytick.color':'#435970','svg.fonttype':'path','pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(14.6,9.1),sharex=False,gridspec_kw={'height_ratios':[1,1.05]})
fig.subplots_adjust(left=.088,right=.978,bottom=.17,top=.831,wspace=.265,hspace=.33)
colors=['#213d57','#058e80','#de921e','#c43c56']
rows=[]
for j,x in enumerate([75,80,85]):
 ax,bx=axs[:,j]
 g=d[d.初始年龄==x]
 for col,clr,marker,lab in zip(g.columns[2:],colors,['o','s','^','D'],['0','−0.10','−0.15','−0.20']):
  ax.plot(g.期限+2019,g[col],lw=1.7,c=clr,label='λ = '+lab,marker=marker,ms=3.5,markeredgewidth=0)
 ax.set_title(f'Age {x}',weight='bold',fontsize=19,pad=9)
 ax.set_ylim(min(0,d.iloc[:,2:].min().min()*1.1),d.iloc[:,2:].max().max()*1.1);ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
 ax.tick_params(labelbottom=True)
 
 if j==0:ax.set_ylabel('Annual fixed rate (bp)',labelpad=8);bx.set_ylabel('Central mortality rate',labelpad=8)
 with np.load(root/'4.2 蒙特卡洛模拟'/f'mx_{x}_10000.npz') as dat:
  assert list(dat['pop'])==list(pop) and list(dat['sex'])==sex
  np.testing.assert_array_equal(dat['age'],x+years-2020)
  S=aggregate(dat['mx'].reshape(10000,34,15))
 np.testing.assert_allclose(S.mean(0),pd.read_csv(f/'结果/02_模拟生存率.csv').query('初始年龄==@x').P平均生存率.to_numpy(),atol=1e-12)
 R=np.zeros_like(S)
 for i,(c,g,pt,b,e) in enumerate(fits):
  a=x+years-2020
  point=pt[a-20,np.arange(15)]
  np.testing.assert_allclose(point,[ref.at[(c,g,age,t),'pred_mx'] for age,t in zip(a,years)],rtol=1e-10)
  mx=point*np.exp(e[draw].cumsum(1)*b[a-20])
  R+=w[i]*np.exp(-mx.cumsum(1))
 for tag,s,line,fill,ls in [('Lee–Carter',R,'#c35b21','#f8ba80','--'),('TimesFM',S,'#1365a3','#74b9ed','-')]:
  m=rates(s);lo,med,hi=np.percentile(m,[5,50,95],axis=0)
  bx.fill_between(years,lo,hi,color=fill,alpha=.56 if tag!='TimesFM' else .39,lw=0)
  bx.plot(years,med,ls,color=line,lw=2)
  for t,l,v,h in zip(years,lo,med,hi):rows.append([x,t,x+t-2020,tag,l,v,h])
 bx.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
 bx.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.3f' if x==75 else '%.2f'))
 
 for a in [ax,bx]:
  a.set_xticks([2020,2023,2026,2029,2032,2034]);a.spines["bottom"].set_visible(False);a.set_xlim(2019.65,2034.4)
  a.tick_params(length=0,pad=7,labelsize=12)
  if a is ax: a.set_xlabel("Maturity (years)",fontsize=12)
  else: a.set_xlabel("Calendar year",fontsize=12)
  if a is ax: a.set_xticklabels([1,4,7,10,13,15])
  a.grid(axis='y',color='#dbe4eb',lw=.7);a.set_axisbelow(True)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.997),ncol=4,frameon=False,fontsize=16,columnspacing=1.8)
fig.legend(handles=[Line2D([],[],color='#1365a3',lw=2,label='TimesFM median'),Patch(facecolor='#74b9ed',alpha=.55,label='TimesFM 90% interval'),Line2D([],[],color='#c35b21',ls='--',lw=2,label='Lee–Carter median'),Patch(facecolor='#f8ba80',alpha=.55,label='Lee–Carter 90% interval')],loc='lower center',bbox_to_anchor=(.51,.006),ncol=4,frameon=False,fontsize=14,columnspacing=1.25,handlelength=1.8,handletextpad=.55)
fig.savefig(p/'paper/Fig5_2.pdf',bbox_inches='tight',dpi=350)
fig.savefig(p/'paper/Fig5_2.svg',bbox_inches='tight')
pd.DataFrame(rows,columns=['age','year','attained','model','P05','P50','P95']).to_csv(p/'rates.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(10.5,3.2),sharey=True)
fig.subplots_adjust(top=.74,bottom=.18,wspace=.15)
for j,x in enumerate([75,80,85]):
 ax=axs[j];g=d[d.初始年龄==x]
 for col,clr,marker,lab in zip(g.columns[3:],colors[1:],['s','^','D'],['−0.10','−0.15','−0.20']):
  ax.plot(g.期限,g[col]-g.iloc[:,2],lw=1.7,c=clr,label='λ = '+lab,marker=marker,ms=3.5,markeredgewidth=0)
 ax.set_title(f'Age {x}',weight='bold',fontsize=14,pad=7)
 ax.set_xticks([1,4,7,10,13,15]);ax.set_xlabel('Maturity (years)',fontsize=11)
 ax.tick_params(length=0,pad=5,labelsize=10);ax.grid(axis='y',color='#dbe4eb',lw=.7);ax.set_axisbelow(True)
axs[0].set_ylim(0,(d.iloc[:,5]-d.iloc[:,2]).max()*1.1)
axs[0].set_ylabel('Annual risk premium (bp)',fontsize=11)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,1.04),ncol=3,frameon=False,fontsize=13)
fig.savefig(p/'paper/Fig5_3.pdf',bbox_inches='tight',dpi=350)
