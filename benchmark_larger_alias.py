"""Reproduce independent exact taxonomy aliases for optional native X reviews."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json
import cv2
from benchmark_target_search import extract
from vision_runtime import Detector,high_accuracy_settings,iou
from target_search import parse_query,scene_targets,larger_model_targets
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'larger_alias_results'

def match(pred,refs):
    used=set();unmatched=0
    for d in sorted(pred,key=lambda x:-x.confidence):
        overlap,j=max(((iou(d.box,b),i) for i,b in enumerate(refs) if i not in used),default=(0,-1))
        if overlap>=.5:used.add(j)
        else:unmatched+=1
    return used,unmatched

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);a=p.parse_args()
    f=DATA/'manifest.json';pol=DATA/'frozen_policy.json';cfg=json.loads((DATA/'frozen_config.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['manifest_sha256']
    assert hashlib.sha256(pol.read_bytes()).hexdigest()==cfg['policy_sha256']
    rows=json.loads(f.read_text());policy=json.loads(pol.read_text());expected=json.loads((DATA/'summary.json').read_text())
    out=ROOT/'runs'/'larger_alias_benchmark';out.mkdir(parents=True,exist_ok=True);extract(rows,a.metadata,out)
    def frame(r):
        img=cv2.imread(str(out/f"{r['id']}.jpg"));assert img is not None;return img
    profile=high_accuracy_settings();assert profile.weight==policy['model'] and profile.confidence==policy['threshold']
    model=Detector(profile,'cpu');model.detect(frame(rows[0]));counts=Counter();cats=defaultdict(Counter)
    for i,r in enumerate(rows,1):
        q=parse_query(r['query']);assert q.prompt==r['query'] and q.aliases==frozenset([q.prompt])
        pred=model.detect(frame(r))
        b=[e.detection for e in scene_targets(pred,q,profile.confidence)]
        c=[e.detection for e in larger_model_targets(pred,q)]
        refs=[t['box'] for t in r['truth'] if not t['audit_excluded']]
        bm,bu=match(b,refs);cm,cu=match(c,refs)
        d={'refs':len(refs),'negative':int(r['verified_negative']),'queries':1,'base_match':len(bm),'base_unmatched':bu,'base_negative_hit':int(r['verified_negative'] and bool(b)),'match':len(cm),'unmatched':cu,'negative_hit':int(r['verified_negative'] and bool(c)),'gain':len(cm-bm),'loss':len(bm-cm)}
        counts.update(d);cats[q.prompt].update(d)
        if i%25==0:print('Completed',i,len(rows),flush=True)
    precision=counts['match']/max(1,counts['match']+counts['unmatched']);recall=counts['match']/max(1,counts['refs'])
    result={'counts':dict(counts),'precision_proxy':precision,'recall':recall,'f1_proxy':2*precision*recall/max(precision+recall,1e-9),'categories':{k:dict(x) for k,x in cats.items()}}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    for k,v in result.items():assert v==expected[k],(k,v,expected[k])
    print(json.dumps({k:v for k,v in result.items() if k!='categories'},indent=2))
    print('All frozen count-based results reproduced.')
if __name__=='__main__':main()
