"""Produce review sheets and compute exact/perceptual hash overlap checks before inference."""
import argparse,hashlib
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw
import itertools

def dhash(path):
 with Image.open(path) as im:
  p=list(im.convert('L').resize((9,8)).getdata())
  return sum((p[r*9+c]>p[r*9+c+1])<<(r*8+c) for r in range(8) for c in range(8))

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=Path('dataset/everyday_objects365'))
 a=p.parse_args();root=a.dataset
 prior=[]
 for f in Path('dataset').rglob('*.jpg'):
  if root in f.parents or Path('dataset/everyday_pilot') in f.parents:continue
  try:prior.append((str(f),hashlib.sha256(f.read_bytes()).hexdigest(),dhash(f)))
  except Exception:pass
 rows={}
 for split in ['development','holdout']:
  source=root/split;manifest=pd.read_csv(source/'manifest.csv',dtype=str)
  truth=pd.read_csv(source/'ground_truth.csv',dtype={'ImageID':str})
  out=root/'audit';out.mkdir(exist_ok=True)
  selected=[]
  for r in manifest.to_dict('records'):
   f=source/'images'/(r['ImageID']+'.jpg')
   dh=dhash(f);h=hashlib.sha256(f.read_bytes()).hexdigest()
   selected.append((r['ImageID'],f,h,dh))
  rows[split]=selected
  for start in range(0,len(selected),20):
   sheet=Image.new('RGB',(1400,5*220),'white');d=ImageDraw.Draw(sheet)
   for k,(id,f,h,dh) in enumerate(selected[start:start+20]):
    im=Image.open(f).convert('RGB');im.thumbnail((346,194));w,h=im.size;l=ImageDraw.Draw(im)
    labels=truth.loc[truth.ImageID==id]
    colors=['#ffff00','#00ff88','#ff4499','#00ccff','#ff8800','#d0beff']
    for j,r in enumerate(labels.to_dict('records')):
     x=r['XMin']*w;y=r['YMin']*h
     l.rectangle((x,y,r['XMax']*w,r['YMax']*h),outline=colors[j%6],width=2)
     l.text((x,max(0,y-10)),r['Object'],fill=colors[j%6],stroke_width=1,stroke_fill='black')
    a1=k%4*350+2;b=k//4*220+2
    sheet.paste(im,(a1,b));d.text((a1,b+196),id,fill='black')
   sheet.save(out/f'{split}_{start//20:02d}.jpg',quality=92)
  print(split,len(selected),'images',len(truth),'boxes',flush=True)
 overlap=[]
 for (a,f,h,dh),(b,g,j,dk) in itertools.product(rows['development'],rows['holdout']):
  if h==j or (dh^dk).bit_count()<=4:overlap.append({'first':a,'second':b,'type':'cross_split','distance':(dh^dk).bit_count()})
 for split in rows:
  for a,f,h,dh in rows[split]:
   for b,j,dk in prior:
    if h==j or (dh^dk).bit_count()<=4:overlap.append({'first':a,'second':Path(b).stem,'type':f'{split}_prior','distance':(dh^dk).bit_count()})
 pd.DataFrame(overlap,columns=['first','second','type','distance']).to_csv(root/'audit'/'potential_duplicates.csv',index=False)
 print('Potential duplicates',len(overlap),flush=True)
if __name__=='__main__':main()
