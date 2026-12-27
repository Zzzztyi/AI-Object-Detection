"""Screen broad everyday recognition configurations on development images only.
A frozen selection is then eligible for a disjoint holdout; unmatched predictions
are provisional false-positive proxies because source annotations may be incomplete.
"""
import argparse,json,statistics
from collections import defaultdict,Counter
from pathlib import Path
from time import perf_counter
import pandas as pd
from PIL import Image
from ultralytics import YOLO, YOLOE
from webcam_open import DEFAULT_OBJECTS
def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.


ROOT=Path('dataset/everyday_objects365')
OUT=Path('everyday_results')
RENAME={'mouse':'computer mouse','remote':'remote control','tv':'screen',
'dining table':'table','desk':'table','pen/pencil':'pen or pencil','head phone':'headphones',
'eyeglasses':'glasses','sunglasses':'glasses','mobile phone':'cell phone','coffee cup':'cup',
'computer keyboard':'keyboard','television':'screen','computer monitor':'screen',
'pen':'pen or pencil','pencil':'pen or pencil','wallet or purse':'wallet','plant pot':'potted plant','water bottle':'bottle','notebook':'book'}
TARGETS=set(pd.read_csv(ROOT/'development'/'audited_ground_truth.csv').Object)
COCO_SHARED=TARGETS-{'glasses','headphones','key','pen or pencil','plate','wallet'}
PROMPTS=['person','chair','couch','table','desk','laptop','computer monitor','television','computer keyboard',
'computer mouse','mobile phone','remote control','book','backpack','bottle','cup','bowl','plate','fork','spoon',
'apple','banana','refrigerator','microwave','toothbrush','clock','eyeglasses','sunglasses','pen','pencil',
'headphones','umbrella','vase','potted plant','wallet or purse','key','door','hair comb','eraser','globe',
'sports ball','bed','sink','mirror','handbag','scissors','water bottle','calculator','notebook','towel',
'toaster','kettle','shoes','hair dryer','toothpaste','soap dispenser','orange','sandwich','pizza',
'candle','lamp','watch','window','stapler','pencil case','shoe','handbag','water bottle']
# Avoid duplicate prompts and synonyms that were not mapped for assessed classes.
PROMPTS=list(dict.fromkeys(PROMPTS))
CONFIGS={'coco_n':('yolo11n.pt',None),'v3_broad':('yoloe-26s-seg.pt',DEFAULT_OBJECTS.split(',')),
'everyday_s':('yoloe-26s-seg.pt',PROMPTS),'everyday_m':('yoloe-26m-seg.pt',PROMPTS),
'objects365_s':('yolo26s-objv1-150.pt',None),'objects365_l':('yolo26l-objv1-150.pt',None)}
THRESHOLDS=[.10,.15,.20,.25,.35,.45,.55,.65]

def load_split(split):
 root=ROOT/split
 ids=list(pd.read_csv(root/'audited_manifest.csv').ImageID)
 truth=defaultdict(list)
 for r in pd.read_csv(root/'audited_ground_truth.csv').to_dict('records'):
  truth[(r['ImageID'],r['Object'])].append([r['XMin'],r['YMin'],r['XMax'],r['YMax']])
 return root,ids,truth

def canonical(n):
 return RENAME.get(n.lower(),n.lower())

def predict(name,split):
 root,ids,_=load_split(split)
 weight,prompts=CONFIGS[name];model=YOLOE(weight) if prompts else YOLO(weight)
 if prompts:
  model.set_classes(prompts)
 # actual model inference at 640; only assessed labels retained for metrics.
 def one(id):
  with Image.open(root/'images'/f'{id}.jpg') as im:
   r=model.predict(im.convert('RGB'),imgsz=640,conf=.05,device='cpu',verbose=False)[0]
  pred=[]
  for b,c,k in zip(r.boxes.xyxyn.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.int().cpu().tolist()):
   label=canonical(r.names[k])
   if label in TARGETS:pred.append([label,c,b])
  return pred
 one(ids[0])
 data={};ts=[]
 for j,i in enumerate(ids):
  t=perf_counter();data[i]=one(i);ts.append(perf_counter()-t)
  if (j+1)%25==0:print(name,split,j+1,len(ids),flush=True)
 out={'model':name,'split':split,'median_seconds':statistics.median(ts),'predictions':data,
      'supported':sorted(TARGETS.intersection(canonical(x) for x in model.names.values()))}
 (OUT/f'{split}_{name}.json').write_text(json.dumps(out))
 return out

def nms_canonical(rows,threshold):
 # If synonyms map to the same label, suppress nearly identical overlapping boxes.
 kept=[]
 for label,conf,b in sorted(rows,key=lambda x:-x[1]):
  if conf<threshold:continue
  if any(l==label and iou(b,a)>=.75 for l,_,a in kept):continue
  kept.append((label,conf,b))
 return kept

def metric(ids,truth,data,threshold,labels):
 cnt=defaultdict(lambda:[0,0,0]);unmatched=[]
 for id in ids:
  by=defaultdict(list)
  for label,conf,b in nms_canonical(data[id],threshold):
   if label in labels:by[label].append([conf,b])
  for label in labels:
   gt=truth[(id,label)];used=set()
   for conf,b in by[label]:
    matches=[(iou(b,g),k) for k,g in enumerate(gt) if k not in used]
    best=max(matches,default=(0,-1))
    if best[0]>=.5:
     cnt[label][0]+=1;used.add(best[1])
    else:
     cnt[label][1]+=1;unmatched.append({'ImageID':id,'Object':label,'Confidence':conf,'Box':b})
   cnt[label][2]+=len(gt)-len(used)
 tp,fp,fn=map(sum,zip(*cnt.values()))
 p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0
 f=2*p*r/(p+r) if p+r else 0
 return dict(TP=tp,Unmatched=fp,FN=fn,Precision_proxy=p,Recall=r,F1_proxy=f,Coverage=sum(v[0]>0 for v in cnt.values())),cnt,unmatched

def summary(split,model,result,threshold):
 root,ids,truth=load_split(split);rows=[]
 for label,classes in [('full',TARGETS),('shared_coco',COCO_SHARED),('extra',TARGETS-COCO_SHARED)]:
  m,_,_=metric(ids,truth,result['predictions'],threshold,classes)
  rows.append(dict(Model=model,Subset=label,Threshold=threshold,Median_seconds=result['median_seconds'],**m))
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['development','holdout'],default='development')
 ap.add_argument('--models',nargs='+',choices=list(CONFIGS),default=list(CONFIGS));args=ap.parse_args()
 OUT.mkdir(exist_ok=True)
 rows=[]
 for model in args.models:
  f=OUT/f'{args.split}_{model}.json'
  if f.exists():r=json.loads(f.read_text())
  else:
   print('Running',model,args.split,flush=True);r=predict(model,args.split)
  ts=THRESHOLDS if args.split=='development' else [.25]
  for t in ts:rows+=summary(args.split,model,r,t)
  df=pd.DataFrame(rows);df.to_csv(OUT/f'{args.split}_sweep.csv',index=False)
  q=df[(df.Subset=='full') & (df.Model==model)].sort_values('F1_proxy',ascending=False)
  print(q.head(1).to_string(index=False),flush=True)
 print('EVERYDAY_SCREEN_READY',flush=True)
if __name__=='__main__':main()
