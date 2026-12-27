"""Reconstruct the audited calibration and holdout sets from published image IDs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from prepare_dataset import LABELS, BASE, METADATA, download_file, valid_jpeg

def main():
    root=Path("dataset")
    metadata=root/"metadata"
    metadata.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv("benchmark_results/manifest.csv",dtype={"ImageID":str})
    for name,url in METADATA.items():
        if not download_file(BASE+url,metadata/name):
            raise RuntimeError(f"Could not download {name}")
    classes=pd.read_csv(metadata/"classes.csv",header=None,names=["LabelName","Object"])
    classes=classes[classes.Object.isin(LABELS)]
    boxes=pd.read_csv(metadata/"boxes.csv",dtype={"ImageID":str}).merge(classes,on="LabelName")
    verified=pd.read_csv(metadata/"verified.csv",dtype={"ImageID":str}).merge(classes,on="LabelName")
    for split in ["calibration","holdout"]:
        ids=set(manifest.loc[manifest.Split==split,"ImageID"])
        folder=root/split
        images=folder/"images"
        images.mkdir(parents=True,exist_ok=True)
        def fetch(i):
            return i,download_file(f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg",
                                   images/f"{i}.jpg",valid_jpeg)
        with ThreadPoolExecutor(max_workers=8) as pool:
            failed=[i for i,ok in pool.map(fetch,sorted(ids)) if not ok]
        if failed:
            raise RuntimeError(f"{split}: {len(failed)} files unavailable; rerun to resume")
        boxes[boxes.ImageID.isin(ids)][["ImageID","Object","XMin","YMin","XMax","YMax"]].to_csv(folder/"ground_truth.csv",index=False)
        verified[verified.ImageID.isin(ids)].to_csv(folder/"reviewed_labels.csv",index=False)
        print(f"{split}: {len(ids)} photos",flush=True)
if __name__=="__main__":
    main()
