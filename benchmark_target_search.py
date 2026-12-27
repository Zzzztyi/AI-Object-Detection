"""Reproduce fixed-threshold target search from audited source-image cases.

Place original Objects365 v2 validation patch18.tar.gz, patch19.tar.gz and
patch20.tar.gz in <metadata>/patches. Raw photos are extracted only to runs/.
"""
import argparse,collections,hashlib,json,tarfile
from pathlib import Path
import cv2
from vision_runtime import Detector,settings,iou
from target_search import parse_query,prompt_settings,scene_targets,add_text_candidates,normalise,TEXT_THRESHOLD

ROOT=Path(__file__).resolve().parent

def extract(cases,metadata,out):
    groups=collections.defaultdict(dict)
    for c in cases:
        source=Path(c['source']);patch=source.parent.name;groups[patch][source.name]=c
    for patch,wanted in groups.items():
        with tarfile.open(metadata/'patches'/f'{patch}.tar.gz','r:gz') as archive:
            for member in archive:
                name=Path(member.name).name
                if not member.isfile() or name not in wanted:continue
                case=wanted[name];data=archive.extractfile(member).read()
                if hashlib.sha256(data).hexdigest()!=case['sha256']:raise ValueError(f"Image hash mismatch: {case['id']}")
                (out/f"{case['id']}.jpg").write_bytes(data)
    missing={c['id'] for c in cases if not (out/f"{c['id']}.jpg").exists()}
    if missing:raise FileNotFoundError(f"Missing {len(missing)} manifest images")

def score(trials,results):
    counts=collections.Counter()
    for t in trials:
        gt=t['truth'];used=set();unmatched=0
        for d in sorted(results[(t['category'],t['id'])],key=lambda d:-d.confidence):
            match,j=max(((iou(d.box,b),k) for k,b in enumerate(gt) if k not in used),default=(0,-1))
            if match>=.5:used.add(j)
            else:unmatched+=1
        counts.update({'truth':len(gt),'tp':len(used),'unmatched':unmatched,'fn':len(gt)-len(used),'negative_hit':int(not gt and unmatched>0),'trials':1,'negatives':int(not gt)})
    p=counts['tp']/max(1,counts['tp']+counts['unmatched']);r=counts['tp']/max(1,counts['truth'])
    return {**counts,'precision_proxy':p,'recall':r,'f1_proxy':2*p*r/max(p+r,1e-9)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--split',choices=['development','holdout'],required=True);p.add_argument('--query',help='Optional exact manifest query for a smaller reproducibility run');a=p.parse_args()
    cases=[c for c in json.loads((ROOT/'target_search_results/cases.json').read_text()) if c['split']==a.split and not c['audit_exclusion']]
    if a.query:
        cases=[c for c in cases if c['query']==a.query]
        if not cases:p.error('--query must exactly match a manifest query')
    out=ROOT/'runs'/'target_search_benchmark'/a.split;out.mkdir(parents=True,exist_ok=True);extract(cases,a.metadata,out)
    scene_model=Detector(settings('everyday'),'cpu');scene={}
    for i in sorted({c['id'] for c in cases}):scene[i]=scene_model.detect(cv2.imread(str(out/f'{i}.jpg')),.35)
    del scene_model
    native={};text_only={};hybrid={}
    for query in sorted({c['query'] for c in cases}):
        q=parse_query(query);text_model=Detector(prompt_settings(q),'cpu')
        for c in [c for c in cases if c['query']==query]:
            key=(c['category'],c['id']);frame=cv2.imread(str(out/f"{c['id']}.jpg"));base=scene_targets(scene[c['id']],q);extra=text_model.detect(frame)
            native[key]=[e.detection for e in base];text_only[key]=[d for d in extra if d.confidence>=TEXT_THRESHOLD and normalise(d.label)==normalise(q.prompt)];hybrid[key]=[e.detection for e in add_text_candidates(base,extra,q)]
        del text_model
        print('Completed',query,flush=True)
    result={name:score(cases,rows) for name,rows in [('native',native),('text_only',text_only),('hybrid',hybrid)]}
    summary_name='summary.json' if not a.query else 'summary_'+a.query.replace(' ','_')+'.json'
    (out/summary_name).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
