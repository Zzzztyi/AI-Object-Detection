from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import random
import shutil
import pandas as pd
from PIL import Image

root = Path("dataset/open_images")
images = root / "images"
images.mkdir(parents=True, exist_ok=True)
labels = ["Mobile phone", "Book", "Coffee cup", "Eraser", "Glasses"]

classes = pd.read_csv(root / "classes.csv", header=None,
                      names=["LabelName", "Object"])
classes = classes[classes["Object"].isin(labels)]
boxes = pd.read_csv(root / "boxes.csv", dtype={"ImageID": str})
boxes = boxes.merge(classes, on="LabelName")
invalid = boxes[(boxes["IsGroupOf"] == 1) | (boxes["IsDepiction"] == 1)]
boxes = boxes[~boxes["ImageID"].isin(invalid["ImageID"])]
verified = pd.read_csv(root / "verified.csv", dtype={"ImageID": str})
verified = verified.merge(classes, on="LabelName")

def valid(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False

def save_results():
    available = set(boxes["ImageID"])
    ids = {p.stem for p in images.glob("*.jpg")
           if p.stem in available and valid(p)}
    selected = boxes[boxes["ImageID"].isin(ids)]
    columns = ["ImageID", "Object", "XMin", "YMin", "XMax", "YMax"]
    selected[columns].to_csv(root / "ground_truth.csv", index=False)
    verified[verified["ImageID"].isin(ids)].to_csv(
        root / "reviewed_labels.csv", index=False)
    for label in labels:
        count = selected.loc[selected["Object"] == label, "ImageID"].nunique()
        print(f"{label}: {count} images", flush=True)
    print(f"Total: {len(ids)} unique images", flush=True)
    return ids

def download(image_id):
    path = images / f"{image_id}.jpg"
    temp = path.with_suffix(".part")
    if valid(path):
        return
    try:
        url = f"https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
        with urlopen(url, timeout=6) as response, temp.open("wb") as file:
            shutil.copyfileobj(response, file)
            expected = response.headers.get("Content-Length")
        if expected and temp.stat().st_size != int(expected):
            raise ValueError("Incomplete image download")
        if not valid(temp):
            raise ValueError("Invalid image")
        temp.replace(path)
        print(f"Downloaded {image_id}", flush=True)
    except Exception:
        print(f"Skipped {image_id}", flush=True)
    finally:
        temp.unlink(missing_ok=True)

print("Recovering existing images...", flush=True)
existing = save_results()
rng = random.Random(42)
candidates = set()
for label in labels:
    ids = set(boxes.loc[boxes["Object"] == label, "ImageID"])
    missing = max(0, 6 - len(ids & existing))
    if missing:
        pool = sorted(ids - existing)
        rng.shuffle(pool)
        candidates.update(pool[:min(12, missing * 3)])

print(f"Trying {len(candidates)} additional images...", flush=True)
with ThreadPoolExecutor(max_workers=8) as executor:
    list(executor.map(download, sorted(candidates)))

print("Final results:", flush=True)
save_results()
print("Finished", flush=True)
