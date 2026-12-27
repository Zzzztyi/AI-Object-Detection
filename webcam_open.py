"""Live open-vocabulary detection with a reproducible optional desk profile."""
import argparse
import json
from pathlib import Path
import cv2
from ultralytics import YOLOE

DEFAULT_OBJECTS = ("person,door,eyeglasses,mobile phone,eraser,globe,"
                   "refrigerator,book,sports ball,cup,bottle,chair,laptop,"
                   "keyboard,computer mouse,hair comb,pen,pencil,scissors")
PROJECT = Path(__file__).resolve().parent

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--objects", help="Comma-separated custom objects")
    modes.add_argument("--profile", choices=["desk","desk-precise"], help="Use a four-class benchmark profile")
    p.add_argument("--confidence", type=float, help="Override confidence threshold")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", type=Path, help="Test a still image without opening a camera")
    p.add_argument("--output", type=Path, default=Path("detection_result.jpg"))
    args=p.parse_args()
    if args.confidence is not None and not 0.05<=args.confidence<=0.95:
        p.error("--confidence must be between 0.05 and 0.95")
    return args

def get_settings(args):
    if args.profile:
        filename = "desk_profile.json" if args.profile == "desk" else "desk_precise_profile.json"
        profile=json.loads((PROJECT/"benchmark_results"/filename).read_text())
        objects=profile["objects"]
        confidence=profile["confidence"]
    else:
        objects=[s.strip() for s in (args.objects or DEFAULT_OBJECTS).split(",") if s.strip()]
        confidence=0.25
    confidence=args.confidence if args.confidence is not None else confidence
    if not objects:
        raise ValueError("Specify at least one object")
    return objects, confidence

def detect(model,frame,confidence):
    result=model.predict(frame,conf=confidence,imgsz=640,verbose=False)[0]
    image=result.plot(masks=False)
    cv2.putText(image,f"Confidence: {confidence:.2f} | +/- adjust | Q quit",
                (15,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
    return image,result

def main():
    args=parse_args()
    objects,confidence=get_settings(args)
    print("Objects:",", ".join(objects),flush=True)
    print(f"Confidence: {confidence:.2f}",flush=True)
    model=YOLOE(str(PROJECT/"yoloe-26s-seg.pt"))
    model.set_classes(objects)
    if args.image:
        frame=cv2.imread(str(args.image))
        if frame is None:
            raise RuntimeError(f"Cannot open image: {args.image}")
        image,result=detect(model,frame,confidence)
        if not cv2.imwrite(str(args.output),image):
            raise RuntimeError(f"Cannot save {args.output}")
        print(f"Saved {args.output} ({len(result.boxes)} detections)")
        return
    cap=cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera. Check macOS camera permission.")
    try:
        while True:
            ret,frame=cap.read()
            if not ret:
                break
            image,_=detect(model,frame,confidence)
            cv2.imshow("Open-Vocabulary Object Detection",image)
            key=cv2.waitKey(1)&0xff
            if key==ord("q"):
                break
            if key in (ord("+"),ord("=")):
                confidence=min(0.95,round(confidence+0.05,2))
            elif key==ord("-"):
                confidence=max(0.05,round(confidence-0.05,2))
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__=="__main__":
    main()
