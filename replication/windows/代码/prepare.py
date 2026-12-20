from pathlib import Path
import json,sys
CODE=Path(__file__).parent
pre="""from pathlib import Path
exec((Path(__file__).parent/'common.py').read_text(encoding='utf-8-sig'))
"""
cfgbase=json.loads((CODE/'timestral_base.json').read_text(encoding='utf-8-sig'))
sys.argv=['ts',cfgbase['source'],cfgbase['weights']]
s=(CODE/'timestral_abc.py').read_text(encoding='utf-8-sig').replace('from .verify','from 实验代码.verify').replace('root=Path(__file__).resolve().parents[1]','root=A')
s=s[:s.index("    run=root/")]+"""    startyear=end-49
    global w,pop
    assert pops==P and sexes==sex
    pop=dict(zip(P,W[end]));w=np.array(W[end])/sum(W[end])
    rec=dict(excluded_pops=list(lt.EXCLUDED_POPS))
"""+s[s.index('    cfg=dict(case='):]
s=s.replace('    write(run/\'config.json\',cfg)',"""    cfg['train_origins']=list(range(end-40,end-19,5))
    cfg['refit_origins']=cfg['train_origins']+[end-10]""").replace('years=(1950,2004)','years=(startyear,end)').replace('81,55','81,50').replace('t-1949','t-startyear+1').replace('n+15','n+10').replace('[:,:15]','[:,:10]').replace('prediction_length=15','prediction_length=10').replace('keys([1989])','keys([end-10])').replace('keys([2004])','keys([end])').replace('range(0,102,17)','range(0,170,17)')
s=s[:s.index('        with (logs/')]+s[s.index('    rng,opt=reset()'):]
s=s[:s.index('            folder=run/')]+"""            state={k:v.clone() for k,v in mod.state_dict().items()}
"""+s[s.index('        stale=0 if loss'):]
s=s[:s.index('    plan=dict')]+"""    print('selected',end,len(selected),best,flush=True)
    mod.load_state_dict(state)
"""+s[s.index('    assert abs(validate()-best)'):]
s=s[:s.index('    folder=run/')]+s[s.index('    mod.requires_grad_'):]
s=s[:s.index("    out=run/")]+"""    arr=np.stack([forecasts[c,g] for c in pops for g in sexes]).reshape(17,2,81,10,9)
    score('Timestral',end,np.exp(arr[...,4]),arr)
    for h in mod.handles:h.remove()
"""
s='\n'.join(x for x in s.splitlines() if not x.strip().startswith('write(logs/'))

s=s.replace('    start=time.time()',"""    cfg.update(validation=[end-9,end],forecast=[end+1,end+10],history_start=end-49)
    dump('config.json',cfg);dump('base.json',base)
    start=time.time()""")
s=s.replace('        opt.step()',"""        opt.step()
        event(phase,num,lr,total.item())""")
s=s.replace('    mod.load_state_dict(state)',"""    dump('selection.json',dict(steps=len(selected),step_rates=selected,best_epoch=len(selected)//10,val_loss=best))
    pd.DataFrame(history).to_csv(run/'history.csv',index=False)
    save_file(state,str(run/'validation.safetensors'))
    mod.load_state_dict(state)""")
s=s.replace('    mod.requires_grad_(False).eval()',"""    save_file(mod.state_dict(),str(run/'refit.safetensors'))
    mod.requires_grad_(False).eval()""")
s=s.replace('        if loss<best:',"        pd.DataFrame(history).to_csv(run/'history.csv',index=False)\n        if loss<best:")
s=s.replace("source,weights=map(Path,sys.argv[1:3])","cfgbase=json.loads((CODE/'timestral_base.json').read_text(encoding='utf-8-sig'))\nsource,weights=map(Path,[cfgbase['source'],cfgbase['weights']])")
s+="""
for end in [1999,2009]:
 setup_run('Timestral',end)
 with torch.cuda.stream(torch.cuda.Stream()):main('B',.0001)
 torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
"""
(CODE/'timestral10.py').write_text(pre+s,encoding='utf8')
s=(CODE/'chronos2_front2.py').read_text(encoding='utf-8-sig').replace('from .','from 实验代码.')
s=s[:s.index('    import argparse')]+"""    from chronos import Chronos2Pipeline
    torch.set_num_threads(4)
    cfg=json.loads((CODE/'chronos_template.json').read_text(encoding='utf-8-sig'))
    pops=cfg['population_codes'];targets=cfg['targets']
    assert pops==P and cfg['sex']==sex and cfg['lr']==.0001
    w=np.array(W[end])/sum(W[end])
    cfg['train_origins']=list(range(end-40,end-19,5))
    cfg['refit_origins']=cfg['train_origins']+[end-10]
"""+s[s.index('    data={}'):]
s=s.replace('years=(1950,2004)','years=(end-49,end)').replace('81,55','81,50').replace('cols,:15','cols,:10').replace('40:55','40:50').replace('t=origin-1949','t=origin-end+50').replace('t+15','t+10').replace('else 55','else 50').replace('range(6))/6','range(10))/10').replace('predict(i,s,55)','predict(i,s,50)')
s=s.replace("            save_file(mods.state_dict(),str(run/'weights/best/adapter.safetensors'))","            state={k:v.clone() for k,v in mods.state_dict().items()}").replace("mods.load_state_dict(load_file(str(run/'weights/best/adapter.safetensors')))","mods.load_state_dict(state)").replace("print(row,flush=True)","print(end,len(steps),v,flush=True)")
s='\n'.join(line for line in s[:s.index('    frame=expected_keys')].splitlines() if not any(x in line for x in ['save(logs','save_file(','to_csv(']))
s+="""
    print('selected',end,len(rates))
    q=q.reshape(17,2,81,10,9)
    score('Chronos',end,np.exp(q[...,4]),q)
"""

s=s.replace('    data={}',"""    cfg.update(train_population=dict(zip(P,W[end])),validation=[end-9,end],forecast=[end+1,end+10],history_start=end-49)
    cfg.pop('joint_loss_sha256',None)
    dump('config.json',cfg)
    dump('base.json',dict(weights=str(WEIGHTS),sha256=HASHES))
    data={}""")
s=s.replace('        opt.step()',"""        opt.step()
        event(stage,step+1,lr,total)""")
s=s.replace('        hist.append(row)',"""        hist.append(row)
        pd.DataFrame(hist).to_csv(run/'history.csv',index=False)""")
s=s.replace('    mods.load_state_dict(state)',"""    dump('selection.json',dict(steps=len(rates),step_rates=rates,best_epoch=len(rates)//10,val_loss=best))
    save_file(state,str(run/'validation.safetensors'))
    mods.load_state_dict(state)""")
s=s.replace("    print('selected',end,len(rates))","    save_file(mods.state_dict(),str(run/'refit.safetensors'))\n    print('selected',end,len(rates))")
s+="""
for end in [1999,2009]:
 setup_run('Chronos-2',end)
 main();gc.collect();torch.cuda.empty_cache()
"""
(CODE/'chronos10.py').write_text(pre+s,encoding='utf8')

