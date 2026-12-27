"""Create systematic review sheets for unmatched holdout predictions after freezing.
Red: prediction; green: same canonical-label source boxes. For a fixed sample,
a crop and small full scene are shown. Review labels only, never retune the candidate.
"""
import json,random
from pathlib import Path
from PIL import Image,ImageDraw
import pandas as pd
OUT=Path('everyday_results');ROOT=Path('dataset/everyday_objects365/holdout')
def main():
    gt=pd.read_csv(ROOT/'audited_ground_truth.csv')
    out=OUT/'unmatched_audit';out.mkdir(exist_ok=True)
    # Systematic seeded random sample: 60 unmatched per model (or all when fewer).
    # Audit rate is descriptive, not a rewrite of pilot source metrics.
    docs=[]
    for name in ['coco_n','v3_broad','candidate']:
        rows=json.loads((OUT/f'holdout_{name}_unmatched.json').read_text())
        rng=random.Random(917);indices=list(range(len(rows)));rng.shuffle(indices)
        indices=indices[:min(60,len(indices))]
        for n,j in enumerate(indices):
            r=rows[j];r['Model']=name;r['PredictionID']=j;r['AuditID']=f'{name}_{n:02d}'
            docs.append(r)
        for begin in range(0,len(indices),12):
            sheet=Image.new('RGB',(1200,3*235),'white');draw=ImageDraw.Draw(sheet)
            for k,j in enumerate(indices[begin:begin+12]):
                row=rows[j];id=row['ImageID'];box=row['Box']
                im=Image.open(ROOT/'images'/f'{id}.jpg').convert('RGB')
                w,h=im.size
                b=tuple(round(v*(w if i%2==0 else h)) for i,v in enumerate(box))
                marked=im.copy();d=ImageDraw.Draw(marked)
                d.rectangle(b,outline='#ff3333',width=max(2,w//220))
                for v in gt[(gt.ImageID==id)&(gt.Object==row['Object'])].itertuples():
                    d.rectangle((v.XMin*w,v.YMin*h,v.XMax*w,v.YMax*h),outline='#00cc55',width=max(2,w//220))
                bw=b[2]-b[0];bh=b[3]-b[1]
                crop=marked.crop((max(0,b[0]-max(bw//3,8)),max(0,b[1]-max(bh//3,8)),min(w,b[2]+max(bw//3,8)),min(h,b[3]+max(bh//3,8))))
                crop.thumbnail((195,205));marked.thumbnail((100,205))
                x=k%4*300;y=k//4*235
                sheet.paste(crop,(x,y));sheet.paste(marked,(x+197,y))
                draw.text((x+2,y+207),f'{name}_{begin+k:02d} {row["Object"]} {row["Confidence"]:.2f}',fill='black')
            sheet.save(out/f'{name}_{begin//12}.jpg',quality=90)
    (out/'sample_manifest.json').write_text(json.dumps(docs,indent=2))
    print('Unmatched audit sample:',len(docs),'predictions',flush=True)
if __name__=='__main__':main()
