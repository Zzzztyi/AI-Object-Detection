"""Cross-reference two different eraser examples, without using a query as its own reference."""
from ultralytics import YOLOE
from PIL import Image
from pathlib import Path
from benchmark import overlap
import numpy as np
import pandas as pd

def main():
    root=Path('dataset/eraser_test')
    gt=pd.read_csv(root/'ground_truth.csv',dtype={'ImageID':str})
    rows=[]
    for a,b in [(0,1),(1,0)]:
        ref,tgt=gt.iloc[a],gt.iloc[b]
        refp=root/'images'/f'{ref.ImageID}.jpg'
        tgtp=root/'images'/f'{tgt.ImageID}.jpg'
        with Image.open(refp) as im:
            w,h=im.size
        prompt={'bboxes':np.array([[ref.XMin*w,ref.YMin*h,ref.XMax*w,ref.YMax*h]]),
                'cls':np.array([0])}
        model=YOLOE('yoloe-26s-seg.pt')
        res=model.predict(str(tgtp),refer_image=str(refp),visual_prompts=prompt,imgsz=640,conf=.08,verbose=False)[0]
        p=[(c,overlap([tgt.XMin,tgt.YMin,tgt.XMax,tgt.YMax],box))
           for c,box in zip(res.boxes.conf.tolist(),res.boxes.xyxyn.tolist())]
        for threshold in [.08,.15,.25]:
            selected=[(c,iou) for c,iou in p if c>=threshold]
            rows.append({'Reference':ref.ImageID,'Target':tgt.ImageID,'Confidence':threshold,
                         'Detections':len(selected),'Matched':any(iou>=.5 for _,iou in selected),
                         'Best_IoU':max([iou for _,iou in selected],default=0)})
        print('Completed',ref.ImageID,'->',tgt.ImageID,flush=True)
    pd.DataFrame(rows).to_csv('benchmark_results/eraser_visual_probe.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":
    main()
