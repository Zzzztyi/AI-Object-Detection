import argparse
import csv
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="bus.jpg")
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

model = YOLO("yolo11n.pt")
results = model.predict(source=args.source, conf=args.conf, save=True)

result = results[0]
counts = {}

for class_id in result.boxes.cls.tolist():
    label = result.names[int(class_id)]
    counts[label] = counts.get(label, 0) + 1

print(counts)
with open("counts.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Object", "Count"])
    for label, count in counts.items():
        writer.writerow([label, count])

with open("detections.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Object", "Confidence", "x1", "y1", "x2", "y2"])

    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        confidence = box.conf.item()
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        writer.writerow([label, round(confidence, 3), x1, y1, x2, y2])