import argparse
import cv2
from ultralytics import YOLOE

parser = argparse.ArgumentParser()
parser.add_argument("--objects", default="person,door,eyeglasses,mobile phone,eraser,globe,refrigerator,book,sports ball,cup,bottle,chair,laptop,keyboard,computer mouse,hair comb,pen,pencil,scissors")
args = parser.parse_args()

objects = [name.strip() for name in args.objects.split(",") if name.strip()]

model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(objects)
confidence = 0.25

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap.release()
    raise RuntimeError("Cannot open camera")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.predict(frame, conf=confidence, verbose=False)[0]
        image = result.plot(masks=False)

        cv2.putText(image, f"Confidence: {confidence:.2f} | +/- to adjust",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        cv2.imshow("Open-Vocabulary Object Detection", image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('+'), ord('=')):
            confidence = min(0.95, round(confidence + 0.05, 2))
        elif key == ord('-'):
            confidence = max(0.05, round(confidence - 0.05, 2))
finally:
    cap.release()
    cv2.destroyAllWindows()