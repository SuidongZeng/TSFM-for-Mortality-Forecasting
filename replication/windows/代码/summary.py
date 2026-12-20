from pathlib import Path
import json,pandas as pd,numpy as np
j=Path(__file__).resolve().parents[1]
models=['TimesFM 3.0-Finetune','Timestral','Chronos-2','simpleNN','CDF Transformation','MT3w','QLC-NNJC','LC','RH','Li-Lee','CBD','Perfect','Deaths Curve Framework']
allrows=[]
for start in [2000,2010]:
 period=f'{start}-{start+9}'
 for model in models:
  path=j/'结果'/period/model
  row=dict(window=period,model=model,status='pending',population_year=start-1)
  if (path/'steps.csv').exists():row.update(status='incomplete')
  if (path/'predictions.csv').exists() and (path/'observations.csv').exists():
   params=json.loads((path/'selection.json').read_text())
   split=json.loads((path/'split.json').read_text())
   assert split['train_origins']==list(range(start-41,start-20,5)) and split['refit_origins']==split['train_origins']+[start-11]
   steps=pd.read_csv(path/'steps.csv')
   assert len(steps[steps.stage=='refit'])==params['steps']
   for f in ['validation.safetensors','refit.safetensors','history.csv','base.json','config.json']:
    assert (path/f).stat().st_size>0
   pred=pd.read_csv(path/'predictions.csv')
   obs=pd.read_csv(path/'observations.csv')
   assert len(pred)==27540 and len(obs)==27540 and pred.iloc[:,:4].equals(obs.iloc[:,:4])
   assert not pred.duplicated(['pop','sex','age','year']).any() and set(pred.year)==set(range(start,start+10))
   assert np.isfinite(pred.iloc[:,4:].values).all() and (np.diff(pred.iloc[:,5:].values,axis=1)>=0).all()
   row.update(status='complete',steps=params['steps'],seed=42,rows=len(pred),**pd.read_csv(path/'metrics.csv').iloc[0].to_dict(),folder=str(path.relative_to(j)))
  allrows.append(row)
df=pd.DataFrame(allrows)
df.to_csv(j/'汇总.csv',encoding='utf-8-sig',index=False)
complete=df[df.status=='complete'].copy()
if len(complete):
 print(complete[['window','model','steps','MAPE_pct','Log_RMSE','Log_Pinball','C80_pct','ACE_pp','Annuity_RMSE','TermLife_RMSE']].round(7).to_string(index=False))
 complete.to_csv(j/'已完成.csv',encoding='utf-8-sig',index=False)

