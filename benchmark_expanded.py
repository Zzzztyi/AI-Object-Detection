"""Reproduce either frozen extra-category benchmark using authorized local source photos.

Place exact source bytes as <source_id>.jpg in --images-dir. No source images or weights
are redistributed. The automatic unmatched score is a precision proxy; review unmatched
and out-of-scope predictions before interpreting the results, especially partial labels.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from expanded_detection import ExpandedDetector
from vision_runtime import Detector, Detection, settings, iou

ROOT=Path(__file__).resolve().parent
NATIVE_ALIASES={"tape":"adhesive tape","pencil case":"pencil case","measuring cup":"measuring cup"}


def scoped_score(rows):
    per_class=defaultdict(Counter)
    matched_scenes=defaultdict(set)
    unmatched=[]
    off_scope=[]
    negative_hits=0
    for row in rows:
        scope={x.lower() for x in row["scope"]}
        refs=[(q["target"].lower(),q["box"])for q in row["refs"]]
        for label,_ in refs:per_class[label]["references"]+=1
        predictions=sorted(row["predictions"],key=lambda p:-p["confidence"])
        negative_hits+=int(row["negative"]and any(p["label"]in scope for p in predictions))
        for pred in predictions:
            label=pred["label"]
            if label not in scope:
                off_scope.append({"id":row["id"],**pred})
                continue
            overlap,k=max([(iou(pred["box"],box),i)for i,(name,box)in enumerate(refs)
                           if name==label],default=(0.,-1))
            if overlap>=.5:
                per_class[label]["matched"]+=1
                matched_scenes[label].add(row["id"])
                refs.pop(k)
            else:
                per_class[label]["unmatched_proxy"]+=1
                unmatched.append({"id":row["id"],"partial_reference":row["partial_reference"],**pred})
    matched=sum(x["matched"]for x in per_class.values())
    reference=sum(x["references"]for x in per_class.values())
    return {"images":len(rows),"references":reference,"matched":matched,
            "unmatched_proxy":len(unmatched),"recall":matched/max(1,reference),
            "precision_proxy":matched/max(1,matched+len(unmatched)),
            "negative_scenes":sum(r["negative"]for r in rows),"negative_hits":negative_hits,
            "per_class":per_class,"matched_scenes_per_class":{k:len(v)for k,v in matched_scenes.items()},
            "unmatched_for_manual_review":unmatched,"out_of_scope_for_manual_review":off_scope}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","mps"],default="cpu")
    parser.add_argument("--cohort",choices=["exhaustive","scoped"],default="exhaustive",
                        help="Primary all-class audit or separate earlier scoped evaluation")
    args=parser.parse_args()
    if args.output.exists():parser.error("Refusing to overwrite an existing benchmark report")
    manifest_name="manifest.json" if args.cohort=="exhaustive" else "manifest_scoped.json"
    manifest=json.loads((ROOT/"expanded_results"/manifest_name).read_text())
    paths={}
    # Check every source byte before running any evaluation, so a truncated sample
    # cannot be mistaken for the frozen acceptance result.
    for row in manifest:
        path=args.images_dir/f'{row["id"]}.jpg'
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row["source_sha256"]:
            parser.error(f'Missing or incorrect source image: {row["id"]}.jpg')
        paths[row["id"]]=path
    base=Detector(settings("everyday"),args.device)
    baseline=[];supplemental=[]
    torch.set_num_threads(1)
    for row in manifest:
        frame=cv2.imread(str(paths[row["id"]]))
        if frame is None:raise RuntimeError(f'Cannot decode source {row["id"]}')
        start=perf_counter()
        base_dets=base.detect(frame)
        base_elapsed=perf_counter()-start
        def prediction(d:Detection,label:str):
            return {"label":label,"confidence":d.confidence,"box":list(d.box)}
        baseline.append({**row,"seconds":base_elapsed,
                         "predictions":[prediction(d,NATIVE_ALIASES[d.label.lower()])
                                        for d in base_dets if d.label.lower()in NATIVE_ALIASES]})
        print(f'Baseline {row["id"]}: {len(baseline)}/{len(manifest)}',flush=True)
    torch.set_num_threads(2)
    extra=ExpandedDetector(args.device)
    for row in manifest:
        # Original independent supplemental evaluation used PIL RGB. The
        # baseline separately used OpenCV decoding, as above.
        image=np.asarray(Image.open(paths[row["id"]]).convert("RGB"))
        frame=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
        start=perf_counter()
        extra_dets=extra.detect(frame)
        extra_elapsed=perf_counter()-start
        supplemental.append({**row,"seconds":extra_elapsed,
                             "predictions":[{"label":d.label.lower(),"confidence":d.confidence,
                                              "box":list(d.box)}for d in extra_dets]})
        print(f'Expanded {row["id"]}: {len(supplemental)}/{len(manifest)}',flush=True)
    result={"cohort":args.cohort,"everyday":scoped_score(baseline),"extra_categories":scoped_score(supplemental),
            "manual_review_required":True,
            "scope_note":"A prediction outside a photo's labeled scope is not an automatic false positive."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8")as handle:json.dump(result,handle,indent=2)
    print(f"Saved local benchmark report to {args.output}")


if __name__=="__main__":
    main()
