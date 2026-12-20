from pathlib import Path
import numpy as np,pandas as pd,json,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent))
from 实验数据 import lifetables as lt
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42,'text.color':'#203954'})
names='澳大利亚 奥地利 比利时 加拿大 瑞士 丹麦 西班牙 芬兰 法国 英国 意大利 日本 荷兰 挪威 葡萄牙 瑞典 美国'.split()
pred=pd.read_csv(p/'重训/预测/predictions.csv').query('year<=2034')
pops=sorted(pred['pop'].unique())
assert pops=='AUS AUT BEL CAN CHE DNK ESP FIN FRATNP GBR_NP ITA JPN NLD NOR PRT SWE USA'.split()
obs=pd.concat([lt.load(sex=g,years=(2005,2019),ages=(20,100)) for g in ['female','male']])
D={}
for k,d in obs.groupby(['pop','sex','age']):
    assert np.array_equal(d.sort_values('year').year,np.arange(2005,d.year.max()+1))
    D[k]=(d.sort_values('year').mx.values).tolist()
data={}
for (c,g,x),d in pred.groupby(['pop','sex','age']):
    q=np.exp(d.sort_values('year').iloc[:,5:].values.T)
    np.testing.assert_allclose(q[4],d.sort_values("year").pred_mx,rtol=1e-9,atol=1e-14)
    data.setdefault(g+str(x),{})[c]=[D[c,g,x],q.tolist()]
assert len(data)==162 and all(len(v)==17 for v in data.values())
grey,blue,red='#7e9091','#1979ba','#e4462e'
bands=['#e7f1f8','#c3deed','#91b5e8']
for g,label in [('both','Fig5_1_equal_sexes')]:
    age=60
    portrait=label.startswith('Fig5_1')
    if portrait:
        fig,axs=plt.subplots(6,3,figsize=(7.2,8.4))
        fig.subplots_adjust(left=.025,right=.975,top=.982,bottom=.044,wspace=.14,hspace=.44)
    else:
        fig,axs=plt.subplots(3,6,figsize=(10.8,3.55))
        fig.subplots_adjust(left=.012,right=.988,top=.974,bottom=.075,wspace=.16,hspace=.48)
    for j,(ax,c,name) in enumerate(zip(axs.flat,pops,names)):
        if g=='both':
            # Fig. 4 averages corresponding sex-specific levels, after exponentiation.
            female,male=[data[key+str(age)][c] for key in ('female','male')]
            h,q=[np.mean([a,b],axis=0).tolist() for a,b in zip(female,male)]
        else:
            h,q=data[g+str(age)][c]
        ax.set_axis_off()
        ax.set_xlim(2004.7,2034.3)
        ax.text(.5,-.055,{'FRATNP':'FRA','GBR_NP':'GBR'}.get(c,c),ha='center',va='top',transform=ax.transAxes,fontsize=9.5,weight='bold')
        lo,hi=min(h+q[0]),max(h+q[8])
        ax.set_ylim(lo-.08*(hi-lo),hi+.08*(hi-lo))
        ax.axvline(2019.5,ls='--',lw=.45,c='#a8b6c2')
        ax.plot(range(2005,2020),h[:15],c=grey,lw=.9)
        t=range(2019,2035)
        for a,b in enumerate(bands):
            ax.fill_between(t,[h[14]]+q[a],[h[14]]+q[8-a],color=b,edgecolor=['#9cc9e6','#78aed6','#557fdd'][a],lw=.45,ls='--' if a<2 else '-')
        ax.plot(t,[h[14]]+q[4],color=red,lw=1.2)

    ax=axs.flat[-1];ax.axis('off')
    ax.legend([Line2D([],[],c=c,lw=1.8) for c in [grey,red]]+[Patch(color=c) for c in bands],['Observed','Forecast median','P10 – P90','P20 – P80','P30 – P70'],loc='center',frameon=False,fontsize=7.6,labelspacing=.29,handlelength=1.7)
    if portrait:
        fig.savefig(p/(label+'.png'),dpi=350)
    else:
        for ext in ['png','svg','pdf']:
            fig.savefig(p/(label+'60岁_3行6列.'+ext),dpi=320)
        if g=='female':
            fig.savefig(p/'60岁_3行6列预览.png',dpi=100)
    plt.close(fig)
