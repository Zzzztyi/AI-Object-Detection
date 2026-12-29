"""Reproduce the independent exact-label larger-model target check.

Use original Objects365 v2 validation patch30.tar.gz and patch42.tar.gz in
<metadata>/patches; files are verified against the audited manifest.
"""
import argparse,collections,hashlib,json,statistics,time
from pathlib import Path
import cv2
from benchmark_target_search import extract
from vision_runtime import Detector,settings,high_accuracy_settings,iou
from target_search import parse_query,prompt_settings,scene_targets,add_text_candidates,larger_model_targets

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'target_detail_results'

def matches(predictions,truth):
    used=set();unmatched=0
    for d in sorted(predictions,key=lambda d:-d.confidence):
        overlap,j=max(((iou(d.box,t),k) for k,t in enumerate(truth) if k not in used),default=(0,-1))
        if overlap>=.5:used.add(j)
        else:unmatched+=1
    return len(used),unmatched,used

def evaluate(rows,base,detail):
    counts=collections.Counter();categories=collections.defaultdict(collections.Counter);types=set()
    for r in rows:
        i=r['id'];truth=[t['box'] for t in r['truth'] if not t['audit_excluded']]
        bm,bu,bset=matches(base[i],truth);m,u,mset=matches(detail[i],truth);n=len(truth)
        values={'truth':n,'trials':1,'negatives':int(not n),'baseline_match':bm,'baseline_unmatched':bu,
                'baseline_negative_hit':int(not n and bool(base[i])),'match':m,'unmatched':u,
                'negative_hit':int(not n and bool(detail[i])),'gained':len(mset-bset),'lost':len(bset-mset)}
        counts.update(values);categories[r['query']].update(values)
        if mset-bset:types.add(r['query'])
    m=counts['match'];u=counts['unmatched'];n=counts['truth']
    p=m/max(1,m+u);r=m/max(1,n)
    return {'counts':dict(counts),'precision_proxy':p,'recall':r,'f1_proxy':2*p*r/max(p+r,1e-9),
            'new_types':len(types),'categories':{k:dict(v) for k,v in categories.items()}}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--metadata',type=Path,required=True);args=parser.parse_args()
    cfg=json.loads((DATA/'frozen_config.json').read_text());f=DATA/'manifest.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['manifest_sha256']
    rows=json.loads(f.read_text());assert len({c['id'] for c in rows})==len(rows)
    out=ROOT/'runs'/'target_detail_benchmark';out.mkdir(parents=True,exist_ok=True);extract(rows,args.metadata,out)
    def frame(r):
        image=cv2.imread(str(out/f"{r['id']}.jpg"));assert image is not None;return image
    native={};detail={};lat=[]
    for profile,k in [(settings('everyday'),'base'),(high_accuracy_settings(),'detail')]:
        model=Detector(profile,'cpu');model.detect(frame(rows[0]))
        for r in rows:
            im=frame(r);start=time.perf_counter();d=model.detect(im);elapsed=time.perf_counter()-start
            q=parse_query(r['query'])
            if k=='base':native[r['id']]=scene_targets(d,q)
            else:
                detail[r['id']]=[e.detection for e in larger_model_targets(d,q)];lat.append(elapsed)
        del model;print('Completed',k,len(rows),flush=True)
    base={}
    for query in sorted({r['query'] for r in rows}):
        q=parse_query(query);model=Detector(prompt_settings(q),'cpu')
        for r in [r for r in rows if r['query']==query]:
            i=r['id'];base[i]=[e.detection for e in add_text_candidates(native[i],model.detect(frame(r)),q)]
        del model;print('Completed text',query,flush=True)
    result={'baseline':evaluate(rows,base,base),'candidate':evaluate(rows,base,detail),'median_x_seconds':statistics.median(lat)}
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v if not isinstance(v,dict) else {a:b for a,b in v.items() if a!='categories'} for k,v in result.items()},indent=2))
    expected=json.loads((DATA/'summary.json').read_text())
    for k in ('baseline','candidate'):
        for field in ('counts','categories','new_types','precision_proxy','recall','f1_proxy'):
            assert result[k][field]==expected[k][field],(k,field,result[k][field],expected[k][field])
    print('All frozen count-based results reproduced.')
if __name__=='__main__':main()
