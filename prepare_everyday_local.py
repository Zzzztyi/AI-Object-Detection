"""Build an everyday-object evaluation pilot from the already available Objects365 v2 validation archive.
Custom disjoint patch subsets; not the official Objects365 benchmark.
"""
import argparse,collections,hashlib,json,random,tarfile
from pathlib import Path
import pandas as pd
from PIL import Image

# Only everyday non-weapon objects; names use a single canonical vocabulary.
NAMES={3:'chair',51:'couch',10:'desk',99:'dining table',74:'laptop',107:'keyboard',
116:'computer mouse',62:'cell phone',133:'remote control',38:'television',19:'book',
39:'backpack',9:'bottle',11:'cup',27:'bowl',16:'plate',89:'fork',94:'spoon',83:'apple',
113:'banana',134:'refrigerator',164:'microwave',227:'toothbrush',95:'clock',
8:'eyeglasses',55:'pen or pencil',126:'headphones',40:'umbrella',31:'vase',26:'potted plant',
239:'wallet',252:'key'}
PATCHES={'development':{22,23,27,30},'holdout':{28,34,36,42}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,default=Path('../objects365-metadata'))
    p.add_argument('--out',type=Path,default=Path('dataset/everyday_objects365'))
    p.add_argument('--per-class',type=int,default=5);args=p.parse_args()
    d=json.loads((args.metadata/'val.json').read_text())
    actual={c['id']:c['name'] for c in d['categories']}
    print('Selected categories:',[(i,actual[i],v) for i,v in NAMES.items()],flush=True)
    exclusions=set()
    for file in Path('dataset').rglob('*.jpg'):
        if args.out in file.parents:continue
        stem=file.stem
        if stem.startswith('o365_') and stem[5:].isdigit():exclusions.add(int(stem[5:]))
    for file in Path('dataset').rglob('manifest.csv'):
        if args.out in file.parents:continue
        try:
            for v in pd.read_csv(file,dtype=str).get('ImageID',[]):
                if isinstance(v,str) and v.startswith('o365_') and v[5:].isdigit():exclusions.add(int(v[5:]))
        except Exception:pass
    ims={}
    patch_split={x:k for k,v in PATCHES.items() for x in v}
    for im in d['images']:
        src=Path(im['file_name'])
        if not src.parent.name.startswith('patch') or src.parent.parent.name!='v2':continue
        patch=int(src.parent.name[5:])
        if patch in patch_split and im['id'] not in exclusions:ims[im['id']]=(im,patch)
    anno=collections.defaultdict(list);bad=set();candidate=collections.defaultdict(set)
    for a in d['annotations']:
        i=a['image_id'];c=a['category_id']
        if i not in ims or c not in NAMES:continue
        im,patch=ims[i];x,y,w,h=a['bbox'];iw=im['width'];ih=im['height']
        if a.get('iscrowd',0) or w<=0 or h<=0:
            bad.add(i);continue
        x1,y1,x2,y2=max(0,x/iw),max(0,y/ih),min(1,(x+w)/iw),min(1,(y+h)/ih)
        if x2<=x1 or y2<=y1:bad.add(i);continue
        anno[i].append((c,[x1,y1,x2,y2]))
        if (x2-x1)*(y2-y1)>=0.018 and x1>0.002 and y1>0.002 and x2<0.998 and y2<0.998:
            candidate[(patch_split[patch],c)].add(i)
    del d
    print('Excluded prior images:',len(exclusions),flush=True)
    rng=random.Random(20261227); selected=collections.defaultdict(set);global_hashes=set()
    for split in PATCHES:
        used=set()
        for c in NAMES:
            choices=sorted(i for i in candidate[(split,c)] if i not in used and i not in bad and len(anno[i])<=8)
            rng.shuffle(choices)
            # Sampling across patches reduces scene clustering.
            bypatch=collections.defaultdict(list)
            for i in choices:bypatch[ims[i][1]].append(i)
            chosen=[]
            while len(chosen)<args.per_class and any(bypatch.values()):
                for patch in sorted(bypatch):
                    if bypatch[patch] and len(chosen)<args.per_class:
                        chosen.append(bypatch[patch].pop())
            used.update(chosen)
            for i in chosen:selected[ims[i][1]].add(i)
            if len(chosen)<args.per_class:print('SHORTFALL',split,NAMES[c],len(chosen),flush=True)
    print('Selected per patch:',{k:len(v) for k,v in selected.items()},flush=True)
    for split,patches in PATCHES.items():
        out=args.out/split;ip=out/'images';ip.mkdir(parents=True,exist_ok=True)
        truth=[];manifest=[]
        for patch in sorted(patches):
            wanted={Path(ims[i][0]['file_name']).name:i for i in selected[patch]}
            archive=args.metadata/'patches'/f'patch{patch}.tar.gz'
            with tarfile.open(archive,'r:gz') as tf:
                for member in tf:
                    name=Path(member.name).name
                    if not member.isfile() or name not in wanted:continue
                    i=wanted[name];im,_=ims[i];image=ip/f'o365_{i}.jpg'
                    stream=tf.extractfile(member)
                    if stream is None:continue
                    data=stream.read();h=hashlib.sha256(data).hexdigest()
                    if h in global_hashes:continue
                    try:
                        import io
                        with Image.open(io.BytesIO(data)) as pic:pic.verify()
                        with Image.open(io.BytesIO(data)) as pic:
                            pic.load()
                            assert pic.size==(im['width'],im['height']) and pic.getexif().get(274,1)==1
                    except Exception:continue
                    global_hashes.add(h);image.write_bytes(data)
                    manifest.append({'ImageID':image.stem,'Patch':patch,'Split':split,'SourceFile':im['file_name'],'SHA256':h})
                    for c,box in anno[i]:
                        truth.append(dict(zip(['ImageID','Object','XMin','YMin','XMax','YMax'],[image.stem,NAMES[c],*box])))
            print('Extracted',split,patch,len(manifest),flush=True)
        pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
        gt=pd.DataFrame(truth);gt.to_csv(out/'ground_truth.csv',index=False)
        gt.groupby('Object').size().to_csv(out/'counts.csv')
        print('COMPLETE',split,len(manifest),len(gt),flush=True)
    print('EVERYDAY_LOCAL_READY',flush=True)
if __name__=='__main__':main()
