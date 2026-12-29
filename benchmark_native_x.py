"""Reproduce the frozen optional X model comparison using original Objects365 archives.
Source photographs stay local and are not included in this repository.
"""
import argparse
from dataclasses import asdict
import copy,hashlib,json
from pathlib import Path
from time import perf_counter
import cv2
import torch
from benchmark_high_accuracy import eligible_cases,evaluate,score
from benchmark_target_search import extract
from vision_runtime import Detector,Settings

ROOT=Path(__file__).resolve().parent
META=ROOT/'native_x_results'
PROFILES={'s':('yolo26s-objv1-150.pt',.35),'l':('yolo26l-objv1-150.pt',.45),'x':('yolo26x-objv1-150.pt',.45)}
def load_frozen():
    cfg=json.loads((META/'frozen_config.json').read_text())
    for name,key in [('manifest.json','manifest_sha256'),('label_map.json','labelmap_sha256')]:
        if hashlib.sha256((META/name).read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Changed frozen source metadata: {name}')
    return cfg,json.loads((META/'manifest.json').read_text()),set(json.loads((META/'label_map.json').read_text()).values())

def compare(cases,raw,labels,cfg):
    result=evaluate(cases,{i:{'base':v['l'],'candidate':v['x']} for i,v in raw.items()},labels,cfg)
    result['gate_checks']['verified_negative_count']=result['verified_negative_photos']>=cfg['gate']['minimum_negative_images']
    result['passed']=all(result['gate_checks'].values())
    result['fast'],_=score(cases,{i:v['s'] for i,v in raw.items()},labels)
    return result

def ontology_sensitivity(rows,raw,labels,cfg):
    # A secondary spelling-only sensitivity check, never used to rescue the frozen gate.
    s=json.loads((META/'ontology_sensitivity.json').read_text())
    alias=s['spelling_aliases'];unsupported=set(s['unsupported_exact'])
    labels={alias.get(x,x) for x in labels if x not in unsupported}
    rows=copy.deepcopy(rows)
    for r in rows:
        for t in r['truth']:
            if t['label'] in unsupported:t['audit_excluded']=True
            t['label']=alias.get(t['label'],t['label'])
    cases=eligible_cases(rows)
    return compare(cases,{str(r['id']):raw[str(r['id'])] for r in cases},labels,cfg)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata',type=Path,required=True,help='Directory containing patches/patch1,2,3,7,9.tar.gz')
    args=parser.parse_args()
    cfg,rows,labels=load_frozen();cases=eligible_cases(rows)
    out=ROOT/'runs/native_x_benchmark';images=out/'images';images.mkdir(parents=True,exist_ok=True)
    extract(cases,args.metadata,images);torch.set_num_threads(2)
    raw={str(c['id']):{} for c in cases};vocabulary=None
    for k,(weight,threshold) in PROFILES.items():
        assert cfg[{'s':'fast','l':'base','x':'candidate'}[k]]=={'primary':k,'threshold':threshold}
        model=Detector(Settings(weight,confidence=threshold),'cpu')
        if hashlib.sha256(Path(model.model.ckpt_path).read_bytes()).hexdigest()!=cfg['weights'][k]:
            raise ValueError(f'Unexpected model weight: {weight}')
        if vocabulary is not None and model.model.names!=vocabulary:raise ValueError('Model vocabularies differ')
        vocabulary=model.model.names
        first=cv2.imread(str(images/f"{cases[0]['id']}.jpg"));model.detect(first)
        for n,c in enumerate(cases):
            frame=cv2.imread(str(images/f"{c['id']}.jpg"))
            if frame is None:raise ValueError(f'Could not decode {c["id"]}')
            start=perf_counter();ds=model.detect(frame);seconds=perf_counter()-start
            raw[str(c['id'])][k]={'preds':[asdict(d) for d in ds],'seconds':seconds}
            if (n+1)%20==0:print(k,n+1,len(cases),flush=True)
        del model
    result=compare(cases,raw,labels,cfg);sensitivity=ontology_sensitivity(rows,raw,labels,cfg)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'ontology_sensitivity_result.json').write_text(json.dumps(sensitivity,indent=2))
    print('Frozen exact gate:',result['passed'],result['gate_checks'])
    print('Ontology sensitivity gate:',sensitivity['passed'])
    for k in ['fast','base','candidate']:
        m=result[k];print(k,{n:m[n] for n in ['matched','truth','precision_proxy','recall','f1_proxy','negative_hit_images','median_seconds']})
if __name__=='__main__':main()
