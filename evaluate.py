from pathlib import Path
from collections import defaultdict
from time import perf_counter
import gc
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

ROOT = Path("dataset/open_images")
OUT = Path("evaluation")
OUT.mkdir(exist_ok=True)
COMMON = ["Mobile phone", "Book", "Coffee cup"]
EXTRA = ["Glasses"]
LABELS = COMMON + EXTRA
CONF = 0.25
IOU = 0.50
SIZE = 640

def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def score(truth, preds, review):
    # If there are no boxes, only verified negatives can be scored.
    if not truth and review != {0}:
        return 0, 0, 0, len(preds)
    if truth and 0 in review:
        return 0, 0, 0, len(preds)
    remaining = list(truth)
    tp = fp = 0
    for conf, box in sorted(preds, key=lambda p: p[0], reverse=True):
        if remaining:
            best = max(range(len(remaining)),
                       key=lambda i: overlap(box, remaining[i]))
            if overlap(box, remaining[best]) >= IOU:
                tp += 1
                remaining.pop(best)
                continue
        fp += 1
    return tp, fp, len(remaining), 0

def metrics(tp, fp, fn):
    return {
        "Precision": round(tp/(tp+fp), 4) if tp+fp else None,
        "Recall": round(tp/(tp+fn), 4) if tp+fn else None
    }

def load_data():
    gt = pd.read_csv(ROOT/"ground_truth.csv", dtype={"ImageID": str})
    rv = pd.read_csv(ROOT/"reviewed_labels.csv", dtype={"ImageID": str})
    truth = defaultdict(list)
    reviews = defaultdict(set)
    ids = sorted(set(gt["ImageID"]))
    for row in gt.itertuples(index=False):
        box = [row.XMin, row.YMin, row.XMax, row.YMax]
        if row.Object in LABELS and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
            truth[(row.ImageID, row.Object)].append(box)
    for row in rv.itertuples(index=False):
        if row.Object in LABELS and row.Confidence in (0, 1):
            reviews[(row.ImageID, row.Object)].add(int(row.Confidence))
    return ids, truth, reviews

def read_image(image_id):
    with Image.open(ROOT/"images"/f"{image_id}.jpg") as original:
        return ImageOps.exif_transpose(original).convert("RGB")

def predict(model, image, mapping):
    result = model.predict(image, conf=CONF, imgsz=SIZE, verbose=False)[0]
    predictions = defaultdict(list)
    if result.boxes is not None:
        boxes = result.boxes.xyxyn.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        for box, conf, cls in zip(boxes, confs, classes):
            name = mapping.get(result.names[cls])
            if name:
                predictions[name].append((conf, box))
    return predictions

def preview(truth, all_preds, ids):
    samples = [(label, next((i for i in ids if truth[(i,label)]), None))
               for label in LABELS]
    samples = [(label, i) for label, i in samples if i]
    if not samples:
        return
    canvas = Image.new("RGB", (960, 240*len(samples)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (label, image_id) in enumerate(samples):
        img = read_image(image_id)
        panels = [
            ("Ground truth", [(1, b) for b in truth[(image_id,label)]]),
            ("YOLO11n (unsupported)" if label in EXTRA else "YOLO11n",
             all_preds["YOLO11n"][image_id][label]),
            ("YOLOE", all_preds["YOLOE"][image_id][label])
        ]
        for c, (title, preds) in enumerate(panels):
            x, y = 320*c, 240*r
            thumb = ImageOps.contain(img, (310, 210))
            canvas.paste(thumb, (x+5, y+25))
            draw.text((x+5, y+5), f"{label}: {title}", fill="black")
            w, h = thumb.size
            for conf, b in preds:
                xy = (x+5+b[0]*w, y+25+b[1]*h,
                      x+5+b[2]*w, y+25+b[3]*h)
                draw.rectangle(xy, outline="lime" if c == 0 else "orange", width=3)
    canvas.save(OUT/"preview.jpg")

def main():
    from ultralytics import YOLO, YOLOE
    ids, truth, reviews = load_data()
    valid_ids = []
    for image_id in ids:
        try:
            read_image(image_id).load()
            valid_ids.append(image_id)
        except (OSError, ValueError):
            print(f"Skipping damaged image: {image_id}")
    ids = valid_ids
    if not ids:
        raise RuntimeError("No labeled photos found")
    print(f"Evaluating {len(ids)} photos", flush=True)
    mappings = {
        "YOLO11n": {"cell phone":"Mobile phone", "book":"Book", "cup":"Coffee cup"},
        "YOLOE": {"mobile phone":"Mobile phone", "book":"Book",
                  "coffee cup":"Coffee cup", "eyeglasses":"Glasses"}
    }
    all_preds, rows, times = {}, [], []
    for name in mappings:
        print(f"Running {name}...", flush=True)
        mapping = mappings[name]
        if name == "YOLO11n":
            model = YOLO("yolo11n.pt")
        else:
            model = YOLOE("yoloe-26s-seg.pt")
            model.set_classes(list(mapping))
        # Warm up both models before measuring prediction time.
        predict(model, read_image(ids[0]), mapping)
        start = perf_counter()
        all_preds[name] = {}
        for image_id in ids:
            preds = predict(model, read_image(image_id), mapping)
            all_preds[name][image_id] = preds
            for label in mapping.values():
                tp, fp, fn, ignored = score(
                    truth[(image_id,label)], preds[label], reviews[(image_id,label)])
                rows.append({"Model":name, "ImageID":image_id, "Class":label,
                             "TP":tp, "FP":fp, "FN":fn, "Ignored":ignored})
        times.append({"Model":name,"Seconds_per_image":round((perf_counter()-start)/len(ids),4)})
        del model
        gc.collect()
    detail = pd.DataFrame(rows)
    counts = ["TP", "FP", "FN", "Ignored"]
    per_class = detail.groupby(["Model","Class"], as_index=False)[counts].sum()
    for key in ["Precision", "Recall"]:
        per_class[key] = [metrics(r.TP,r.FP,r.FN)[key] for r in per_class.itertuples()]
    common = detail[detail["Class"].isin(COMMON)].groupby("Model", as_index=False)[counts].sum()
    for key in ["Precision", "Recall"]:
        common[key] = [metrics(r.TP,r.FP,r.FN)[key] for r in common.itertuples()]
    detail.to_csv(OUT/"details.csv", index=False)
    per_class.to_csv(OUT/"per_class.csv", index=False)
    common.to_csv(OUT/"summary.csv", index=False)
    pd.DataFrame(times).to_csv(OUT/"timing.csv", index=False)
    preview(truth, all_preds, ids)
    print("\nShared classes comparison (phone, book, coffee cup):")
    print(common.to_string(index=False))
    print("\nPer-class results (glasses only supported by YOLOE):")
    print(per_class.to_string(index=False))
    print("\nFinished. Results saved in evaluation/")

if __name__ == "__main__":
    main()
