"""Two labeled eraser examples; exploratory prompt probe, not a benchmark."""
from pathlib import Path
import pandas as pd
from PIL import Image
from ultralytics import YOLOE
from benchmark import overlap
from webcam_open import DEFAULT_OBJECTS
ROOT=Path("dataset/eraser_test")
PROMPTS={
    "broad":DEFAULT_OBJECTS.split(","),
    "eraser":["eraser"],
    "rubber eraser":["rubber eraser"],
    "stationery eraser":["rubber eraser","pencil eraser","white eraser"]
}
def main():
    gt=pd.read_csv(ROOT/"ground_truth.csv",dtype={"ImageID":str})
    rows=[]
    for name,words in PROMPTS.items():
        model=YOLOE("yoloe-26s-seg.pt")
        model.set_classes(words)
        for r in gt.itertuples():
            with Image.open(ROOT/"images"/f"{r.ImageID}.jpg") as img:
                res=model.predict(img.convert("RGB"),imgsz=640,conf=.08,verbose=False)[0]
            p=[]
            for b,c,k in zip(res.boxes.xyxyn.tolist(),res.boxes.conf.tolist(),res.boxes.cls.int().tolist()):
                if "eraser" in res.names[k]:
                    p.append((c,overlap([r.XMin,r.YMin,r.XMax,r.YMax],b)))
            for t in [.08,.15,.25]:
                pred=[(c,iou) for c,iou in p if c>=t]
                matches=[(c,iou) for c,iou in pred if iou>=.5]
                rows.append({"Mode":name,"ImageID":r.ImageID,"Confidence":t,
                             "Detections":len(pred),"Matched":bool(matches),
                             "Best_IoU":max([iou for c,iou in pred],default=0)})
        print(name,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv("benchmark_results/eraser_prompt_probe.csv",index=False)
    print(df.groupby(["Mode","Confidence"]).agg(Matched=("Matched","sum"),Detections=("Detections","sum")).to_string())
if __name__=="__main__":
    main()
