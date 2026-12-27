"""Select on development data, freeze the candidate, then run only the selected
configuration and baselines on the holdout. Report provisional unmatched proxies."""
import json
from pathlib import Path
import pandas as pd
from compare_everyday import (OUT,CONFIGS,THRESHOLDS,TARGETS,COCO_SHARED,load_split,
                              metric,predict,iou,nms_canonical)
def get(name,split):
 f=OUT/f'{split}_{name}.json'
 return json.loads(f.read_text()) if f.exists() else predict(name,split)
def combined(primary,other,t1,t2):
 rows={}
 for id,p in primary['predictions'].items():
  p=[r for r in nms_canonical(p,t1) if r[0] in COCO_SHARED]
  extra=[r for r in nms_canonical(other['predictions'][id],t2) if r[0] in TARGETS-COCO_SHARED]
  # A high-IoU contradictory extra should not be superimposed over a known primary detection.
  extra=[r for r in extra if not any(iou(r[2],q[2])>=.75 for q in p)]
  rows[id]=p+extra
 return {'predictions':rows,'median_seconds':primary['median_seconds']+other['median_seconds'],'supported':sorted(set(primary['supported'])|set(other['supported']))}
def scores(ids,truth,r,t):
 full,_,_=metric(ids,truth,r['predictions'],t,TARGETS)
 shared,_,_=metric(ids,truth,r['predictions'],t,COCO_SHARED)
 extra,_,_=metric(ids,truth,r['predictions'],t,TARGETS-COCO_SHARED)
 return full,shared,extra
def pick():
 _,ids,truth=load_split('development');data={n:get(n,'development') for n in CONFIGS}
 base=data['coco_n'];bf,bs,be=scores(ids,truth,base,.25)
 rows=[]
 def record(n,r,t,t2=None):
  f,s,e=scores(ids,truth,r,t if t2 is None else 0)
  latency=r['median_seconds'];passed=(f['F1_proxy']>=bf['F1_proxy']+.025 and s['F1_proxy']>=bs['F1_proxy']-.025
          and s['Precision_proxy']>=bs['Precision_proxy']-.025 and e['Recall']>=.20 and
          f['Coverage']>=bf['Coverage']+2 and latency<=base['median_seconds']*3)
  rows.append({'type':'direct' if t2 is None else 'hybrid','name':n,'threshold':t,'extra_threshold':t2,'full_f1':f['F1_proxy'],'full_recall':f['Recall'],'full_precision_proxy':f['Precision_proxy'],'shared_f1':s['F1_proxy'],'shared_precision_proxy':s['Precision_proxy'],'extra_recall':e['Recall'],'coverage':f['Coverage'],'median_seconds':latency,'pass_development':bool(passed)})
 for name,r in data.items():
  for t in THRESHOLDS:record(name,r,t)
  if name not in ['coco_n','v3_broad']:
   for t in THRESHOLDS:
    record(name,combined(base,r,.25,t),.25,t)
 df=pd.DataFrame(rows);df.to_csv(OUT/'development_selection.csv',index=False)
 qualified=df[df.pass_development].sort_values(['full_f1','shared_f1','median_seconds'],ascending=[False,False,True])
 # If none passes, don't promote or select a weak configuration on the holdout.
 if qualified.empty:
  print('NO_DEVELOPMENT_PASS',flush=True);print(df.sort_values('full_f1',ascending=False).head(10).to_string(index=False),flush=True)
  (OUT/'frozen_selection.json').write_text(json.dumps({'passed':False,'baseline':bf,'shared_baseline':bs},indent=2))
  return None
 row=qualified.iloc[0].to_dict();row['passed']=True
 (OUT/'frozen_selection.json').write_text(json.dumps(row,indent=2));print('FROZEN',row,flush=True)
 return row
def holdout(selection):
 _,ids,truth=load_split('holdout')
 base=get('coco_n','holdout');v3=get('v3_broad','holdout');other=get(selection['name'],'holdout')
 if selection['type']=='hybrid':
  candidate=combined(base,other,selection['threshold'],selection['extra_threshold']);t=0
 else:candidate=other;t=selection['threshold']
 out=[]
 for name,r,thr in [('coco_n',base,.25),('v3_broad',v3,.25),('candidate',candidate,t)]:
  for group,labels in [('full',TARGETS),('shared_coco',COCO_SHARED),('extra',TARGETS-COCO_SHARED)]:
   m,c,u=metric(ids,truth,r['predictions'],thr,labels)
   out.append({'model':name,'subset':group,'threshold':thr,'median_seconds':r['median_seconds'],**m})
   if group=='full':
    (OUT/f'holdout_{name}_unmatched.json').write_text(json.dumps(u,indent=2))
    pd.DataFrame([{'class':k,'TP':v[0],'Unmatched':v[1],'FN':v[2]} for k,v in sorted(c.items())]).to_csv(OUT/f'holdout_{name}_perclass.csv',index=False)
    (OUT/f'holdout_{name}_selected_predictions.json').write_text(json.dumps({i:nms_canonical(r['predictions'][i],thr) for i in ids}))
 tab=pd.DataFrame(out);tab.to_csv(OUT/'holdout_provisional_summary.csv',index=False)
 print(tab.to_string(index=False),flush=True);print('HOLDOUT_PROVISIONAL_READY',flush=True)
if __name__=='__main__':
 f=OUT/'frozen_selection.json'
 if f.exists():
  s=json.loads(f.read_text())
  if not s['passed']:print('NO_DEVELOPMENT_PASS',flush=True);raise SystemExit
 else:s=pick()
 if s:holdout(s)
