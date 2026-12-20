from pathlib import Path
import pandas as pd, json, sys
from itertools import product
def audit(run):
    cfg=json.loads((run/'config.json').read_text())
    first,last=cfg['validation_period']
    windows=pd.read_csv(run/'logs/windows.csv')
    splits={'train':set(),'validation':set(),'test':set()}
    for w in windows.itertuples():
        assert w.target_start==w.origin+1 and w.target_end==w.origin+(15 if w.split=='train' else last-first+1)
        splits[w.split].update((w.pop,w.sex,t) for t in range(w.target_start,w.target_end+1))
    splits['test']=set(product(cfg.get('test_pops',cfg['population_codes']),cfg['sex'],range(2005,2020)))
    assert splits['validation']==set(product(cfg['validation'],cfg['sex'],range(first,last+1)))
    train=windows[windows.split=='train']
    assert train.groupby(['pop','sex']).origin.nunique().size==len(cfg['population_codes'])*len(cfg['sex'])
    gaps=train.groupby(['pop','sex']).origin.diff().dropna().abs()
    assert gaps.min()>=5
    assert train.groupby('pop').target_end.max().to_dict()=={p:first-1 if p in cfg['validation'] else 2004 for p in cfg['population_codes']}
    if first==2000:
        assert len(train)==170 and len(windows)==204
        assert all(sorted(g.origin)==[1964,1969,1974,1979,1984] for _,g in train.groupby(['pop','sex']))
    counts={a+'_'+b:len(splits[a]&splits[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    assert sum(counts.values())==0
    report=dict(target_overlap=counts,unique_targets_by_pop_sex_year={k:len(v) for k,v in splits.items()},
            windows=windows.split.value_counts().to_dict(),minimum_stride=int(gaps.min()),validation=cfg['validation'])
    (run/'logs/split_audit.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':
    audit(Path(sys.argv[1]))
