"""Compare original webcam prompt list and a precision-first four-class mode on the fixed holdout."""
from pathlib import Path
import json
import pandas as pd
from ultralytics import YOLOE
from benchmark import MAPS, LABELS, load_split, predict_all, summarize, common_summary
from webcam_open import DEFAULT_OBJECTS

def main():
    output=Path("benchmark_results")
    sweep=pd.read_csv(output/"calibration_sweep.csv")
    eligible=sweep[sweep.Precision>=.90]
    if eligible.empty:
        raise RuntimeError("No calibration threshold met target precision")
    threshold=float(eligible.sort_values(["Recall","F1","Confidence"],ascending=[False,False,True]).iloc[0].Confidence)
    print("Precision-first threshold selected on calibration:",threshold,flush=True)
    root=Path("dataset/holdout")
    ex=pd.read_csv("audit_exclusions.csv",dtype={"ImageID":str})
    ids,truth,reviews=load_split(root,set(ex[ex.Split=="holdout"].ImageID))
    model=YOLOE("yoloe-26s-seg.pt")
    original=DEFAULT_OBJECTS.split(",")
    broadmap={"mobile phone":"Mobile phone","book":"Book","cup":"Coffee cup","eyeglasses":"Glasses"}
    model.set_classes(original)
    print("Testing broad webcam prompt list...",flush=True)
    preds=predict_all(model,root,ids,broadmap)
    broad=summarize(ids,truth,reviews,preds,LABELS,.25)
    model=YOLOE("yoloe-26s-seg.pt")
    model.set_classes(list(MAPS["YOLOE"]))
    print("Testing precision-first desk profile...",flush=True)
    preds=predict_all(model,root,ids,MAPS["YOLOE"])
    precise=summarize(ids,truth,reviews,preds,LABELS,threshold)
    summary=pd.DataFrame([{"Model":"YOLOE broad webcam","Confidence":.25,**common_summary(broad)},
                          {"Model":"YOLOE desk precision-first","Confidence":threshold,**common_summary(precise)}])
    summary.to_csv(output/"profile_comparison.csv",index=False)
    pd.concat([broad.assign(Model="broad webcam",Confidence=.25),
               precise.assign(Model="desk precision-first",Confidence=threshold)],ignore_index=True).to_csv(output/"profile_per_class.csv",index=False)
    (output/"desk_precise_profile.json").write_text(json.dumps({"objects":list(MAPS["YOLOE"]),"confidence":threshold,
              "source":"calibration_sweep.csv","objective":"precision >= 0.90 then maximize recall"},indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)
    print(pd.concat([broad.assign(Model="broad webcam"),precise.assign(Model="desk precision-first")],ignore_index=True).to_string(index=False),flush=True)
if __name__=="__main__":
    main()
