"""Reproduce the source-audited independent contrastive empty-result deep search evaluation.

Original Objects365 validation archives go under <metadata>/patches.
No model weights or source photos are redistributed.
"""
import argparse,collections,hashlib,json,statistics,time
from pathlib import Path
import cv2
from benchmark_target_search import extract
from vision_runtime import Detector,settings,high_accuracy_settings,iou
from target_search import (parse_query,prompt_settings,deep_prompt_settings,scene_targets,
                           add_text_candidates,larger_model_targets,add_deep_candidates)
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'contrast_deep_results'

def match(predictions,truth):
    used=set();unmatched=0
    for d in sorted(predictions,key=lambda d:-d.confidence):
        overlap,i=max(((iou(d.box,b),j) for j,b in enumerate(truth) if j not in used),default=(0,-1))
        if overlap>=.5:used.add(i)
        else:unmatched+=1
    return used,unmatched

def evaluate(rows,ordinary,high,deep):
    counts=collections.Counter();cats=collections.defaultdict(collections.Counter)
    for r in rows:
        i=r['id'];truth=[t['box'] for t in r['truth'] if not t['audit_excluded']]
        b=ordinary[i];h=high[i];o=deep.get(i,b)
        bm,bu=match(b,truth);hm,_=match(h,truth);om,ou=match(o,truth);n=len(truth)
        v={'truth':n,'queries':1,'negative':int(not n),'base_match':len(bm),'base_unmatched':bu,
           'base_negative_hit':int(not n and bool(b)),'deep_match':len(om),'deep_unmatched':ou,
           'deep_negative_hit':int(not n and bool(o)),'gains':len(om-bm),'losses':len(bm-om),
           'new_beyond_both':len(om-(bm|hm)),'current_either':len(bm|hm),'candidate_or_existing_high':len(om|hm)}
        counts.update(v);cats[r['query']].update(v)
    def score(m,u,n):
        p=m/max(1,m+u);r=m/max(1,n)
        return {'precision_proxy':p,'recall':r,'f1_proxy':2*p*r/max(p+r,1e-9)}
    return {'counts':dict(counts),'categories':{k:dict(v) for k,v in cats.items()},
            'baseline':score(counts['base_match'],counts['base_unmatched'],counts['truth']),
            'candidate':score(counts['deep_match'],counts['deep_unmatched'],counts['truth'])}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((DATA/'frozen_config.json').read_text());f=DATA/'manifest.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['manifest_sha256']
    rows=json.loads(f.read_text());assert len({r['id'] for r in rows})==len(rows)
    out=ROOT/'runs'/'contrast_deep_benchmark';out.mkdir(parents=True,exist_ok=True);extract(rows,a.metadata,out)
    def frame(r):
        x=cv2.imread(str(out/f"{r['id']}.jpg"));assert x is not None;return x
    native={};high={}
    for profile,mode in [(settings('everyday'),'native'),(high_accuracy_settings(),'high')]:
        model=Detector(profile,'cpu');model.detect(frame(rows[0]))
        for r in rows:
            q=parse_query(r['query']);ds=model.detect(frame(r));i=r['id']
            if mode=='native':native[i]=scene_targets(ds,q)
            else:high[i]=[e.detection for e in larger_model_targets(ds,q)]
        del model;print('Completed',mode,len(rows),flush=True)
    jobs=collections.defaultdict(list)
    for r in rows:jobs[r['query']].append(r)
    ordinary={};evidence={}
    for name,rs in sorted(jobs.items()):
        q=parse_query(name);model=Detector(prompt_settings(q),'cpu');model.detect(frame(rs[0]))
        for r in rs:
            i=r['id'];evidence[i]=add_text_candidates(native[i],model.detect(frame(r)),q)
            ordinary[i]=[e.detection for e in evidence[i]]
        del model;print('Completed text',name,flush=True)
    deep={};lat=[]
    for name,rs in sorted(jobs.items()):
        empty=[r for r in rs if not evidence[r['id']]]
        if not empty:continue
        q=parse_query(name);model=Detector(deep_prompt_settings(q),'cpu');model.detect(frame(empty[0]))
        for r in empty:
            i=r['id'];image=frame(r);start=time.perf_counter();pred=model.detect(image);lat.append(time.perf_counter()-start)
            deep[i]=[e.detection for e in add_deep_candidates(evidence[i],pred,q)]
        del model;print('Completed deep text',name,len(empty),flush=True)
    result=evaluate(rows,ordinary,high,deep);result['ordinary_empty_queries']=len(deep);result['additional_x_median_seconds']=statistics.median(lat)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    expected=json.loads((DATA/'summary.json').read_text())
    for key in ('counts','categories','baseline','candidate','ordinary_empty_queries'):
        assert result[key]==expected[key],(key,result[key],expected[key])
    print(json.dumps({k:v for k,v in result.items() if k!='categories'},indent=2))
    print('All frozen count-based results reproduced.')
if __name__=='__main__':main()
