"""Gaussian scores for one initial age. Axis order: path, country, sex, year."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent

def simulate_scores(paths=10000, seed=20261215, countries=17, years=15):
    p=json.loads((base/'persistent.json').read_text())
    assert p['kernel']=='compound_symmetry'
    a,b,w=p['global'],p['country'],p['persistent_share']
    assert 0<=a<=a+b<=1 and 0<=w<=1
    rng=np.random.default_rng(seed)
    def factor(n,s):
        return (np.sqrt(w)*rng.standard_normal((paths,n,s,1))+
                np.sqrt(1-w)*rng.standard_normal((paths,n,s,years)))
    return (np.sqrt(a)*factor(1,1)+np.sqrt(b)*factor(countries,1)+
            np.sqrt(1-a-b)*factor(countries,2))

if __name__=='__main__':
    row=pd.read_csv(base/'joint_parameters.csv',float_precision='round_trip').query('fold==-1 and band=="all"').iloc[0]
    p={'kernel':'compound_symmetry','global':row.a,'country':row.b,
       'specific':row.specific,'persistent_share':row.persistent}
    (base/'persistent.json').write_text(json.dumps(p,indent=2))
    z=simulate_scores()
    m=z.sum(2)
    stats=[z.mean(),z.std(),((m.sum(1)**2-(m**2).sum(1))/(17*16*4)).mean(),
           (z[:,:,0]*z[:,:,1]).mean(),(z[...,0]*z[...,-1]).mean()]
    print(stats)
    np.testing.assert_allclose(stats,[0,1,row.a,row.a+row.b,row.persistent],atol=.015)
