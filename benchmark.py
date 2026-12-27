"""Pilot threshold selection with a disjoint, audited Open Images holdout."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO, YOLOE

COMMON = ["Mobile phone","Book","Coffee cup"]
LABELS = COMMON+["Glasses"]
MAPS = {
    "YOLO11n":{"cell phone":"Mobile phone","book":"Book","cup":"Coffee cup"},
    "YOLOE":{"mobile phone":"Mobile phone","book":"Book",
             "coffee cup":"Coffee cup","eyeglasses":"Glasses"}
}
THRESHOLDS = [0.25,0.35,0.45,0.55,0.65,0.75]
IOU=0.5

def overlap(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0]))
    ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=iw*ih
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0

def score(truth,preds,review):
    # Missing labels are unknown, not negatives.
    if (not truth and review!={0}) or (truth and 0 in review):
        return 0,0,0,len(preds)
    remaining=list(truth)
    tp=fp=0
    for confidence,box in sorted(preds,key=lambda x:x[0],reverse=True):
        if remaining:
            best=max(range(len(remaining)),key=lambda i:overlap(box,remaining[i]))
            if overlap(box,remaining[best])>=IOU:
                tp+=1
                remaining.pop(best)
                continue
        fp+=1
    return tp,fp,len(remaining),0

def load_split(root,excluded):
    gt=pd.read_csv(root/"ground_truth.csv",dtype={"ImageID":str})
    rv=pd.read_csv(root/"reviewed_labels.csv",dtype={"ImageID":str})
    ids=sorted(set(gt.ImageID)-excluded)
    truth, reviews=defaultdict(list),defaultdict(set)
    valid=[]
    for i in ids:
        try:
            with Image.open(root/"images"/f"{i}.jpg") as original:
                original.load()
                if original.getexif().get(274,1)!=1:
                    continue
            valid.append(i)
        except (OSError, ValueError):
            continue
    ids=valid
    for row in gt.itertuples(index=False):
        if row.ImageID in ids and row.Object in LABELS:
            box=[row.XMin,row.YMin,row.XMax,row.YMax]
            if 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1:
                truth[row.ImageID,row.Object].append(box)
    for row in rv.itertuples(index=False):
        if row.ImageID in ids and row.Object in LABELS and row.Confidence in (0,1):
            reviews[row.ImageID,row.Object].add(int(row.Confidence))
    return ids, truth, reviews

def predict_all(model,root,ids,mapping):
    predictions={}
    for i in ids:
        with Image.open(root/"images"/f"{i}.jpg") as img:
            rgb=ImageOps.exif_transpose(img).convert("RGB")
        result=model.predict(rgb,conf=min(THRESHOLDS),imgsz=640,device="cpu",verbose=False)[0]
        p=defaultdict(list)
        if result.boxes is not None:
            for b,c,k in zip(result.boxes.xyxyn.cpu().tolist(),
                             result.boxes.conf.cpu().tolist(),
                             result.boxes.cls.int().cpu().tolist()):
                label=mapping.get(result.names[k])
                if label:
                    p[label].append((c,b))
        predictions[i]=p
    return predictions

def summarize(ids,truth,reviews,predictions,labels,threshold):
    rows=[]
    for label in labels:
        n=[0,0,0,0]
        for i in ids:
            preds=[p for p in predictions[i][label] if p[0]>=threshold]
            for k,v in enumerate(score(truth[i,label],preds,reviews[i,label])):
                n[k]+=v
        rows.append({"Class":label,"TP":n[0],"FP":n[1],"FN":n[2],"Ignored":n[3]})
    df=pd.DataFrame(rows)
    return add_metrics(df)

def add_metrics(df):
    tp,fp,fn=df.TP,df.FP,df.FN
    df["Precision"]=(tp/(tp+fp)).round(4)
    df["Recall"]=(tp/(tp+fn)).round(4)
    df["F1"]=(2*tp/(2*tp+fp+fn)).round(4)
    return df

def common_summary(df):
    return add_metrics(pd.DataFrame([df[df.Class.isin(COMMON)][["TP","FP","FN","Ignored"]].sum()])).iloc[0].to_dict()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibration",type=Path,default=Path("dataset/calibration"))
    parser.add_argument("--holdout",type=Path,default=Path("dataset/holdout"))
    parser.add_argument("--exclusions",type=Path,default=Path("audit_exclusions.csv"))
    parser.add_argument("--output",type=Path,default=Path("benchmark_results"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    exclusions=pd.read_csv(args.exclusions,dtype={"ImageID":str})
    manifests={}
    datasets={}
    for split,root in [("calibration",args.calibration),("holdout",args.holdout)]:
        ids,truth,reviews=load_split(root,set(exclusions[exclusions.Split==split].ImageID))
        if not ids: raise RuntimeError(f"No valid {split} images")
        datasets[split]=(root,ids,truth,reviews)
        manifests[split]=ids
    if set(manifests["calibration"])&set(manifests["holdout"]):
        raise RuntimeError("Calibration and holdout overlap")
    manifest_rows=[]
    for split,ids in manifests.items():
        for i in ids:
            truth=datasets[split][2]
            manifest_rows.append({"Split":split,"ImageID":i,
                                  "Classes":";".join(l for l in LABELS if truth[i,l])})
    pd.DataFrame(manifest_rows).to_csv(args.output/"manifest.csv",index=False)
    print("Calibration:",len(manifests["calibration"]),"Holdout:",len(manifests["holdout"]),flush=True)

    root,ids,truth,reviews=datasets["calibration"]
    model=YOLOE("yoloe-26s-seg.pt")
    model.set_classes(list(MAPS["YOLOE"]))
    print("Predicting calibration dataset...",flush=True)
    preds=predict_all(model,root,ids,MAPS["YOLOE"])
    sweep=[]
    for t in THRESHOLDS:
        table=summarize(ids,truth,reviews,preds,LABELS,t)
        sweep.append({"Confidence":t,**common_summary(table)})
    sweep=pd.DataFrame(sweep)
    sweep.to_csv(args.output/"calibration_sweep.csv",index=False)
    best=float(sweep.sort_values(["F1","Precision","Confidence"],ascending=[False,False,True]).iloc[0].Confidence)
    print(sweep.to_string(index=False),flush=True)
    print("Selected only on calibration:",best,flush=True)

    root,ids,truth,reviews=datasets["holdout"]
    print("Predicting independent holdout...",flush=True)
    preds=predict_all(model,root,ids,MAPS["YOLOE"])
    base=summarize(ids,truth,reviews,preds,LABELS,0.25)
    tuned=summarize(ids,truth,reviews,preds,LABELS,best)
    del model
    baseline=YOLO("yolo11n.pt")
    p11=predict_all(baseline,root,ids,MAPS["YOLO11n"])
    b11=summarize(ids,truth,reviews,p11,COMMON,0.25)
    rows=[]
    per_class=[]
    for name,t,tab in [("YOLO11n",.25,b11),("YOLOE default",.25,base),("YOLOE calibrated",best,tuned)]:
        rows.append({"Model":name,"Confidence":t,**common_summary(tab)})
        per_class.append(tab.assign(Model=name,Confidence=t))
    summary=pd.DataFrame(rows)
    summary.to_csv(args.output/"holdout_summary.csv",index=False)
    pd.concat(per_class,ignore_index=True).to_csv(args.output/"holdout_per_class.csv",index=False)
    profile={"objects":list(MAPS["YOLOE"]),"confidence":best,"source":"calibration_sweep.csv"}
    (args.output/"desk_profile.json").write_text(json.dumps(profile,indent=2)+"\n")
    print("\nIndependent holdout (shared classes):")
    print(summary.to_string(index=False))
    print("\nPer class:")
    print(pd.concat(per_class,ignore_index=True).to_string(index=False))
    print("Results saved:",args.output,flush=True)

if __name__=="__main__":
    main()
