"""Download a reproducible Open Images validation pilot without publishing images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib
import random
import shutil
import pandas as pd
from PIL import Image

LABELS = ["Mobile phone", "Book", "Coffee cup", "Glasses"]
BASE = "https://storage.googleapis.com/openimages/"
METADATA = {
    "classes.csv": "v7/oidv7-class-descriptions-boxable.csv",
    "boxes.csv": "v5/validation-annotations-bbox.csv",
    "verified.csv": "v5/validation-annotations-human-imagelabels-boxable.csv",
}
def download_file(url, path, verify=None):
    if path.exists():
        try:
            if verify:
                verify(path)
            return True
        except (OSError, ValueError):
            pass
    for _ in range(2):
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with urlopen(url, timeout=15) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
                expected = response.headers.get("Content-Length")
            if expected and tmp.stat().st_size != int(expected):
                raise OSError("Incomplete response")
            if verify:
                verify(tmp)
            tmp.replace(path)
            return True
        except (OSError, ValueError):
            tmp.unlink(missing_ok=True)
    return False

def valid_jpeg(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.format != "JPEG":
            raise ValueError("Expected JPEG")
        image.load()
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Nonstandard EXIF orientation; excluded for pilot")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=Path("dataset/metadata"))
    parser.add_argument("--out", type=Path, default=Path("dataset/holdout"))
    parser.add_argument("--exclude", type=Path, default=None,
                        help="Ground-truth CSV from earlier evaluation")
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    args.metadata.mkdir(parents=True, exist_ok=True)
    images = args.out/"images"
    images.mkdir(parents=True, exist_ok=True)
    for name, url in METADATA.items():
        if not download_file(BASE+url, args.metadata/name):
            raise RuntimeError(f"Could not download {name}")
    classes = pd.read_csv(args.metadata/"classes.csv", header=None,
                          names=["LabelName","Object"])
    classes = classes[classes.Object.isin(LABELS)]
    boxes = pd.read_csv(args.metadata/"boxes.csv", dtype={"ImageID":str}).merge(classes,on="LabelName")
    reviewed = pd.read_csv(args.metadata/"verified.csv", dtype={"ImageID":str}).merge(classes,on="LabelName")
    # Exclude whole affected images instead of treating unscorable objects as absent.
    invalid = boxes[(boxes.IsGroupOf==1)|(boxes.IsDepiction==1)|(boxes.IsTruncated==1)]
    boxes = boxes[~boxes.ImageID.isin(invalid.ImageID)]
    excluded = set()
    if args.exclude:
        excluded.update(pd.read_csv(args.exclude,dtype={"ImageID":str}).ImageID)
    boxes = boxes[~boxes.ImageID.isin(excluded)]
    # Limit this pilot to manageable scenes for manually checking individual boxes.
    counts = boxes.groupby(["ImageID","Object"]).size()
    crowded = {key[0] for key,count in counts.items() if count>5}
    boxes = boxes[~boxes.ImageID.isin(crowded)]
    rng = random.Random(args.seed)
    chosen, hashes = set(), set()
    def fetch(i):
        p = images/f"{i}.jpg"
        return i, download_file(
            f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg",p,valid_jpeg)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for label in LABELS:
            pool_ids = sorted(set(boxes.loc[boxes.Object==label,"ImageID"])-chosen)
            rng.shuffle(pool_ids)
            completed = 0
            for start in range(0,min(len(pool_ids),args.per_class*4),8):
                if completed >= args.per_class:
                    break
                for i,ok in pool.map(fetch,pool_ids[start:start+8]):
                    if not ok or completed>=args.per_class:
                        continue
                    h = hashlib.sha256((images/f"{i}.jpg").read_bytes()).hexdigest()
                    if h in hashes:
                        continue
                    hashes.add(h)
                    chosen.add(i)
                    completed += 1
                print(label,completed,flush=True)
    selected = boxes[boxes.ImageID.isin(chosen)].copy()
    selected[["ImageID","Object","XMin","YMin","XMax","YMax"]].to_csv(args.out/"ground_truth.csv",index=False)
    reviewed[reviewed.ImageID.isin(chosen)].to_csv(args.out/"reviewed_labels.csv",index=False)
    selected.groupby("Object").ImageID.nunique().to_csv(args.out/"counts.csv")
    pd.DataFrame({"ImageID":sorted(chosen)}).to_csv(args.out/"manifest.csv",index=False)
    print(f"Complete: {len(chosen)} unique, fully decoded images; metadata in {args.out}")

if __name__=="__main__":
    main()
