"""Reproduce the frozen optional larger-model holdout; source images stay under runs/.

Obtain the original Objects365 v2 validation patch29.tar.gz and patch31.tar.gz
from the official dataset, place them under <metadata>/patches, and run
python benchmark_high_accuracy.py --metadata <metadata>
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median,mean
from time import perf_counter
import cv2
import torch
from benchmark_target_search import extract
from vision_runtime import Detector,settings,Settings,iou

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'high_accuracy_results'

def eligible_cases(manifest):
    return [c for c in manifest if c['verified_negative'] or any(not t['audit_excluded'] for t in c['truth'])]

def score(cases,raw,labels):
    """Greedy same-label IoU matching; unmatched predictions are a proxy."""
    count=Counter();per=defaultdict(Counter);matches=set();negative_hits=0
    for c in cases:
        refs=[t for t in c['truth'] if not t['audit_excluded']]
        excluded=[t for t in c['truth'] if t['audit_excluded']]
        dets=raw[str(c['id'])]['preds'];used=set();negative=False
        count['all_predictions']+=len(dets);count['truth']+=len(refs)
        for t in refs:per[t['label']]['truth']+=1
        for p in sorted(dets,key=lambda p:-p['confidence']):
            label=p['label'].lower()
            if label not in labels:continue
            overlap,j=max(((iou(p['box'],t['box']),i) for i,t in enumerate(refs) if t['label']==label and i not in used),default=(0,-1))
            if overlap>=.5:
                used.add(j);per[label]['matched']+=1;matches.add(refs[j]['source_annotation_id'])
            elif any(t['label']==label and iou(p['box'],t['box'])>=.5 for t in excluded):
                count['excluded_reference_overlap']+=1
            else:
                per[label]['unmatched']+=1;count['unmatched_proxy']+=1
                if c['verified_negative']:negative=True
        count['matched']+=len(used);negative_hits+=int(negative)
    p=count['matched']/max(1,count['matched']+count['unmatched_proxy'])
    r=count['matched']/max(1,count['truth'])
    times=sorted(raw[str(c['id'])]['seconds'] for c in cases)
    result={**count,'precision_proxy':p,'recall':r,'f1_proxy':2*p*r/max(1e-9,p+r),
            'categories_matched':sum(v['matched']>0 for v in per.values()),
            'categories_assessed':sum(v['truth']>0 for v in per.values()),
            'macro_recall':mean(v['matched']/v['truth'] for v in per.values() if v['truth']>0),
            'negative_hit_images':negative_hits,'median_seconds':median(times),
            'p90_seconds':times[int(.9*(len(times)-1))],
            'per_class':{k:dict(v) for k,v in sorted(per.items())}}
    return result,matches

def evaluate(cases,raw,labels,cfg):
    b,bm=score(cases,{i:v['base'] for i,v in raw.items()},labels)
    c,cm=score(cases,{i:v['candidate'] for i,v in raw.items()},labels)
    g=cfg['gate'];eligible=sum(any(not t['audit_excluded'] for t in x['truth']) for x in cases)
    gain=c['matched']-b['matched']
    drops={k:v.get('matched',0)-c['per_class'].get(k,{}).get('matched',0) for k,v in b['per_class'].items() if v.get('truth',0)>=6 and v.get('matched',0)>=3}
    checks={
        'eligible_images':eligible>=g['minimum_eligible_images'],
        'reference_boxes':b['truth']>=g['minimum_reference_boxes'],
        'classes':b['categories_assessed']>=g['minimum_reference_classes'],
        'match_gain':gain>=g['minimum_match_gain'] and gain/max(1,b['matched'])>=g['minimum_relative_match_gain'],
        'precision_proxy':c['precision_proxy']>=b['precision_proxy']-g['maximum_precision_proxy_drop'],
        'f1_proxy':c['f1_proxy']-b['f1_proxy']>=g['minimum_f1_proxy_gain'],
        'category_coverage':c['categories_matched']-b['categories_matched']>=g['minimum_category_coverage_delta'],
        'no_category_collapse':all(v<=g['max_loss_per_class_if_truth_ge6_base_ge3'] for v in drops.values()),
        'negative_hit_images':c['negative_hit_images']-b['negative_hit_images']<=g['maximum_new_verified_negative_hit_images'],
        'candidate_cpu_latency':c['median_seconds']<=g['maximum_candidate_cpu_median_seconds']
    }
    return {'eligible_photos':eligible,'verified_negative_photos':sum(x['verified_negative'] for x in cases),
            'config':cfg,'base':b,'candidate':c,'new_matches':len(cm-bm),'lost_matches':len(bm-cm),
            'class_drops':drops,'gate_checks':checks,'passed':all(checks.values())}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',required=True,type=Path);a=p.parse_args()
    cfg=json.loads((DATA/'frozen_selection.json').read_text())
    cases=eligible_cases(json.loads((DATA/'manifest.json').read_text()))
    labels=set(json.loads((DATA/'label_map.json').read_text()).values())
    out=ROOT/'runs/high_accuracy_benchmark';images=out/'images';images.mkdir(parents=True,exist_ok=True)
    extract(cases,a.metadata,images)
    torch.set_num_threads(4)
    profiles={'base':Settings(cfg['base']['weight'],confidence=cfg['base']['confidence']),'candidate':Settings(cfg['candidate']['weight'],confidence=cfg['candidate']['confidence'])}
    for k,profile in profiles.items():
        assert profile.weight==cfg[k]['weight'] and profile.confidence==cfg[k]['confidence'] and cfg[k]['imgsz']==640
    models={k:Detector(v,'cpu') for k,v in profiles.items()}
    for k,model in models.items():
        weight=Path(model.model.ckpt_path)
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=cfg[k]['sha256']:
            raise ValueError(f'Unexpected model weights: {k}')
    if models['base'].model.names!=models['candidate'].model.names:raise ValueError('Model vocabularies differ')
    def predict(k,frame):
        t=perf_counter();preds=models[k].detect(frame);seconds=perf_counter()-t
        return {'preds':[asdict(d) for d in preds],'seconds':seconds}
    first=cv2.imread(str(images/f"{cases[0]['id']}.jpg"))
    for k in models:predict(k,first)
    raw={}
    for n,c in enumerate(cases):
        frame=cv2.imread(str(images/f"{c['id']}.jpg"))
        if frame is None:raise ValueError(f"Could not decode {c['id']}")
        order=('base','candidate') if n%2==0 else ('candidate','base')
        raw[str(c['id'])]={k:predict(k,frame) for k in order}
    result=evaluate(cases,raw,labels,cfg)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='config'},indent=2))

if __name__=='__main__':main()
