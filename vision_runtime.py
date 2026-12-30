"""Shared detection, display and export primitives for the image and live interfaces."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass,replace
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from webcam_open import DEFAULT_OBJECTS

PROJECT=Path(__file__).resolve().parent
MODES={"everyday":"Everyday · benchmark-selected Objects365 model","coco":"COCO · 80 standard classes","broad":"Open vocabulary · 19 everyday prompts",
       "desk":"Desk · 4 focused classes","desk-precise":"Desk · precision-first"}

@dataclass(frozen=True)
class Settings:
    weight:str
    names:tuple[str,...]=()
    confidence:float=.25

@dataclass(frozen=True)
class Detection:
    label:str
    confidence:float
    box:tuple[float,float,float,float]

def settings(mode:str,objects:str|None=None)->Settings:
    if mode not in MODES:raise ValueError(f"Unknown mode: {mode}")
    if objects is not None:
        if mode!="broad":raise ValueError("Custom objects require broad mode")
        names=tuple(dict.fromkeys(n.strip() for n in objects.split(",") if n.strip()))
        if not names:raise ValueError("Enter at least one object")
        if len(names)>150:raise ValueError("At most 150 text prompts per session")
        return Settings("yoloe-26s-seg.pt",names)
    if mode=="everyday":return Settings("yolo26s-objv1-150.pt",confidence=.35)
    if mode=="coco":return Settings("yolo11n.pt")
    if mode=="broad":return Settings("yoloe-26s-seg.pt",tuple(DEFAULT_OBJECTS.split(",")))
    file="desk_profile.json" if mode=="desk" else "desk_precise_profile.json"
    profile=json.loads((PROJECT/"benchmark_results"/file).read_text())
    return Settings("yoloe-26s-seg.pt",tuple(profile["objects"]),float(profile["confidence"]))

def high_accuracy_settings()->Settings:
    """Frozen optional current-frame model; never changes the live default."""
    return Settings("yolo26x-objv1-150.pt",confidence=.45)

class Detector:
    def __init__(self,profile:Settings,device:str|None=None):
        from ultralytics import YOLO,YOLOE
        weight=PROJECT/profile.weight
        # A bare official weight name lets Ultralytics download it when absent.
        ref=str(weight) if weight.exists() else profile.weight
        self.model=(YOLOE if profile.names else YOLO)(ref)
        if profile.names:self.model.set_classes(list(profile.names))
        self.profile=profile;self.device=device

    def detect(self,frame:np.ndarray,confidence:float|None=None)->list[Detection]:
        t=self.profile.confidence if confidence is None else confidence
        if not .05<=t<=.95:raise ValueError("Confidence must be between .05 and .95")
        kw={"imgsz":640,"conf":t,"verbose":False}
        if self.device:kw["device"]=self.device
        result=self.model.predict(frame,**kw)[0]
        if result.boxes is None:return []
        boxes=result.boxes.xyxy.cpu().tolist()
        confs=result.boxes.conf.cpu().tolist()
        labels=result.boxes.cls.int().cpu().tolist()
        return [Detection(result.names[k],float(c),tuple(map(float,b))) for b,c,k in zip(boxes,confs,labels)]

def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0]));ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=iw*ih
    den=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/den if den>0 else 0.

class BoxSmoother:
    """Two-frame same-label smoothing: no stale/ghost boxes, no fabricated scores.
    Only blend high-overlap matches; fast changes use their current boxes.
    """
    def __init__(self,alpha=.75,min_iou=.65):
        if not 0<alpha<=1 or not 0<=min_iou<=1:raise ValueError("Invalid smoothing parameters")
        self.alpha=alpha;self.min_iou=min_iou;self.previous=[]
    def reset(self):self.previous=[]
    def update(self,detections):
        old=self.previous;used=set();out=[]
        for d in detections:
            pairs=[(iou(d.box,p.box),k) for k,p in enumerate(old) if k not in used and p.label==d.label]
            overlap,k=max(pairs,default=(0,-1))
            if overlap>=self.min_iou and k>=0:
                used.add(k)
                box=tuple(self.alpha*x+(1-self.alpha)*y for x,y in zip(d.box,old[k].box))
                out.append(replace(d,box=box))
            else:out.append(d)
        self.previous=out
        return out

def object_counts(detections):return Counter(d.label for d in detections)
def color_for(label):
    digest=hashlib.sha256(label.encode()).digest()
    return tuple(70+v%166 for v in digest[:3])

def annotate(frame,detections,*,dashboard=False,mode="",confidence=.25,fps=None,paused=False,smooth=False,frame_age_ms=None,skipped=None):
    image=frame.copy();h,w=image.shape[:2]
    for d in detections:
        x1,y1,x2,y2=d.box
        p1=(max(0,min(w-1,round(x1))),max(0,min(h-1,round(y1))))
        p2=(max(0,min(w-1,round(x2))),max(0,min(h-1,round(y2))))
        col=color_for(d.label)
        cv2.rectangle(image,p1,p2,col,2)
        label=f"{d.label} {d.confidence:.2f}"
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.5,1)
        tx=max(0,min(p1[0],w-tw-7));ty=max(th+6,p1[1])
        cv2.rectangle(image,(tx,max(0,ty-th-6)),(min(w-1,tx+tw+6),min(h-1,ty+base)),col,-1)
        cv2.putText(image,label,(tx+3,ty-3),cv2.FONT_HERSHEY_SIMPLEX,.5,(12,12,12),1,cv2.LINE_AA)
    if dashboard:
        lines=[f"AI VISION  |  {mode.upper()}",
               f"{len(detections)} objects   confidence {confidence:.2f}"+(f"   {fps:.1f} infer FPS" if fps else ""),
               "PAUSED" if paused else ("Smoothing on" if smooth else "Live")]
        if frame_age_ms is not None and skipped is not None:
            lines+=[f"Read-to-result {frame_age_ms:.0f} ms | skipped {skipped}"]
        counts=object_counts(detections)
        lines+=["  ".join(f"{name}: {n}" for name,n in counts.most_common(3))] if counts else ["No objects detected"]
        if mode=="everyday":lines+=["P pause, D larger model, E extra categories"]
        lines+=["Q quit  +/- threshold  P pause  S save  T smooth"]
        scale=.47 if w<800 else .59;lh=20 if w<800 else 25
        # Only cover as much of the image as required by text.
        panelw=min(w,max(cv2.getTextSize(line,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0] for line in lines)+20)
        panelh=min(h,len(lines)*lh+12)
        panel=image[:panelh,:panelw]
        dark=np.zeros_like(panel);cv2.addWeighted(panel,.22,dark,.78,0,panel)
        for k,line in enumerate(lines):
            y=lh*(k+1)
            if y>=h:break
            cv2.putText(image,line,(10,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
    return image
