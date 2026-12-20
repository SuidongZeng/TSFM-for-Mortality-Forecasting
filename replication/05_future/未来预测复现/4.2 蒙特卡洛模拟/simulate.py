"""Python 3.13 + numpy 2.1.3、pandas 2.2.3、scipy 1.15.3。
运行 python simulate.py，默认各生成 20、30、40、60、70、75、80、85 岁队列 10,000 条路径。
例如 python simulate.py --ages 20 30 40 --paths 100000
输出 npz 中 mx[路径,国家,性别,年度] 为原尺度中心死亡率，附各维标签。
不同起始年龄复用随机数，仅用于分组比较，未校准跨年龄依赖。
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parent
POPS = 'AUS AUT BEL CAN CHE DNK ESP FIN FRATNP GBR_NP ITA JPN NLD NOR PRT SWE USA'.split()
SEX = ['female', 'male']
YEARS = np.arange(2020,2035)
GRID = ndtri(np.arange(1,10)/10)

def simulate(age, paths=10000, seed=20261215):
    if not 20 <= age <= 86 or not 1 <= paths <= 100000:
        raise ValueError('起始年龄范围 20—86，路径数范围 1—100000')
    d = pd.read_csv(ROOT/'predictions.csv',float_precision='round_trip')
    idx = pd.MultiIndex.from_product([POPS,SEX,YEARS],names=['pop','sex','year'])
    d = d[d.age==age+d.year-2020].set_index(idx.names,verify_integrity=True).loc[idx]
    q = d[[f'log_q{i}' for i in range(10,100,10)]].to_numpy().reshape(17,2,15,9)
    assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
    np.testing.assert_allclose(np.exp(q[...,4]).ravel(),d.pred_mx,rtol=1e-12)
    from persistent import simulate_scores
    Z=simulate_scores(paths=paths,seed=seed)
    mx = np.empty_like(Z)
    for c in range(17):
        for s in range(2):
            z=Z[:,c,s].T
            for t in range(15):
                u,y = z[t],q[c,s,t]
                # 在正态分位空间插值对数死亡率，按首尾相邻节点的斜率线性外推。
                a = np.interp(u,GRID,y)
                a += (np.minimum(u-GRID[0],0)*(y[1]-y[0])/(GRID[1]-GRID[0])
                      + np.maximum(u-GRID[-1],0)*(y[-1]-y[-2])/(GRID[-1]-GRID[-2]))
                mx[:,c,s,t] = np.exp(a)
    assert np.isfinite(mx).all() and (mx>0).all()
    return mx

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ages',nargs='+',type=int,default=[20,30,40,60,70,75,80,85])
    parser.add_argument('--paths',type=int,default=10000)
    args=parser.parse_args()
    for age in args.ages:
        f=ROOT/f'mx_{age}_{args.paths}.npz'
        np.savez(f,mx=simulate(age,args.paths),pop=POPS,sex=SEX,year=YEARS,age=age+YEARS-2020,seed=20261215,source_sha256=hashlib.sha256((ROOT/"predictions.csv").read_bytes()).hexdigest())
        print(f)
