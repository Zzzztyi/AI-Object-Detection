"""Rebuild the exact audited everyday pilot from local official Objects365 v2 files."""
import argparse,hashlib,json,tarfile
from pathlib import Path
from collections import defaultdict
import pandas as pd
from prepare_everyday_local import NAMES
REMAP={'desk':'table','dining table':'table','television':'screen','eyeglasses':'glasses'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,required=True,help='Directory containing val.json and patches/patchNN.tar.gz')
    p.add_argument('--out',type=Path,default=Path('dataset/everyday_objects365'))
    a=p.parse_args();d=json.loads((a.metadata/'val.json').read_text())
    ims={i['id']:i for i in d['images']}
    for split in ['development','holdout']:
        src=pd.read_csv(Path('everyday_results')/f'{split}_manifest.csv',dtype={'ImageID':str})
        target=a.out/split;ip=target/'images';ip.mkdir(parents=True,exist_ok=True)
        ids={int(r.ImageID.removeprefix('o365_')):r for r in src.itertuples()}
        for patch,group in src.groupby('Patch'):
            wanted={Path(r.SourceFile).name:r for r in group.itertuples()}
            with tarfile.open(a.metadata/'patches'/f'patch{patch}.tar.gz','r:gz') as tar:
                for member in tar:
                    name=Path(member.name).name
                    if not member.isfile() or name not in wanted:continue
                    row=wanted[name];f=tar.extractfile(member)
                    if f is None:continue
                    data=f.read()
                    if hashlib.sha256(data).hexdigest()!=row.SHA256:raise RuntimeError(f'SHA mismatch for {row.ImageID}')
                    (ip/f'{row.ImageID}.jpg').write_bytes(data)
        truth=[]
        for ann in d['annotations']:
            i=ann['image_id'];c=ann['category_id']
            if i not in ids or c not in NAMES or ann.get('iscrowd',0):continue
            im=ims[i];x,y,w,h=ann['bbox'];iw=im['width'];ih=im['height']
            b=[max(0,x/iw),max(0,y/ih),min(1,(x+w)/iw),min(1,(y+h)/ih)]
            if b[2]<=b[0] or b[3]<=b[1]:continue
            label=REMAP.get(NAMES[c],NAMES[c])
            truth.append(dict(zip(['ImageID','Object','XMin','YMin','XMax','YMax'],[ids[i].ImageID,label,*b])))
        if not all((ip/f'{r.ImageID}.jpg').is_file() for r in src.itertuples()):raise RuntimeError('Missing selected images')
        src.to_csv(target/'audited_manifest.csv',index=False)
        pd.DataFrame(truth).to_csv(target/'audited_ground_truth.csv',index=False)
        print(split,len(src),len(truth),flush=True)
if __name__=='__main__':main()
