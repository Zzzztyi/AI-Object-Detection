"""Live webcam or recorded video detection with labels, counts, snapshots and CSV export."""
from pathlib import Path
from collections import deque
from time import perf_counter
import argparse,csv
import cv2
from vision_runtime import MODES,settings,Detector,BoxSmoother,annotate
def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=list(MODES),default='everyday')
    p.add_argument('--objects',help='Comma-separated custom labels, broad mode only')
    p.add_argument('--source',default='0',help='Camera index or local video path')
    p.add_argument('--confidence',type=float,default=None)
    p.add_argument('--device',choices=['cpu','mps'],default=None)
    p.add_argument('--smooth',action='store_true',help='Optional smoothing of high-overlap matches')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--output',type=Path,help='Write annotated MP4 video')
    p.add_argument('--csv',type=Path,help='Write per-frame detections')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--capture-dir',type=Path,default=Path('runs/captures'))
    a=p.parse_args()
    if a.confidence is not None and not .05<=a.confidence<=.95:p.error('confidence must be .05-.95')
    if a.max_frames<0:p.error('max-frames must be nonnegative')
    if a.headless and a.source.isdigit() and not a.max_frames:p.error('headless camera requires --max-frames')
    if a.output and a.output.suffix.lower()!='.mp4':p.error('--output must be .mp4')
    return a
def main():
    a=parse_args();profile=settings(a.mode,a.objects)
    confidence=profile.confidence if a.confidence is None else a.confidence
    detector=Detector(profile,a.device)
    capture=cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not capture.isOpened():
        capture.release();raise RuntimeError('Cannot open source. Check camera permissions or video path.')
    smooth=a.smooth;smoother=BoxSmoother();fps_window=deque(maxlen=20)
    writer=log=None;frames=0;paused=False;view=None;frame=None;dets=[]
    try:
        if a.csv:
            a.csv.parent.mkdir(parents=True,exist_ok=True)
            log=a.csv.open('w',newline='');csv_writer=csv.writer(log)
            csv_writer.writerow(['Frame','Object','Confidence','XMin','YMin','XMax','YMax'])
        while True:
            if not paused:
                ok,frame=capture.read()
                if not ok:break
                t=perf_counter()
                dets=detector.detect(frame,confidence)
                if smooth:dets=smoother.update(dets)
                fps_window.append(perf_counter()-t)
                fps=len(fps_window)/max(sum(fps_window),1e-9)
                view=annotate(frame,dets,dashboard=True,mode=a.mode,confidence=confidence,fps=fps,smooth=smooth)
                frames+=1
                if a.output:
                    if writer is None:
                        a.output.parent.mkdir(parents=True,exist_ok=True)
                        nominal=capture.get(cv2.CAP_PROP_FPS)
                        nominal=nominal if 0<nominal<240 else 25.
                        writer=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*'mp4v'),nominal,(view.shape[1],view.shape[0]))
                        if not writer.isOpened():raise RuntimeError('Cannot open output video')
                    writer.write(view)
                if log:
                    for d in dets:csv_writer.writerow([frames,d.label,f'{d.confidence:.4f}',*map(lambda x:round(x,2),d.box)])
                if a.max_frames and frames>=a.max_frames:break
            if a.headless:continue
            if paused:view=annotate(frame,dets,dashboard=True,mode=a.mode,confidence=confidence,paused=True,smooth=smooth)
            cv2.imshow('AI Vision | Everyday Detection',view)
            key=cv2.waitKey(1 if not paused else 40)&0xff
            if key==ord('q'):break
            elif key in (ord('+'),ord('=')):confidence=min(.95,round(confidence+.05,2));smoother.reset()
            elif key==ord('-'):confidence=max(.05,round(confidence-.05,2));smoother.reset()
            elif key==ord('p'):paused=not paused
            elif key==ord('t'):smooth=not smooth;smoother.reset()
            elif key==ord('s') and view is not None:
                from datetime import datetime
                a.capture_dir.mkdir(parents=True,exist_ok=True)
                dest=a.capture_dir/f'capture_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.jpg'
                if not cv2.imwrite(str(dest),view):raise RuntimeError('Cannot save capture')
                print(f'Saved {dest}',flush=True)
    finally:
        capture.release()
        if writer is not None:writer.release()
        if log is not None:log.close()
        if not a.headless:cv2.destroyAllWindows()
    if frames==0:raise RuntimeError('No video frames were read')
    print(f'Processed {frames} frames',flush=True)
if __name__=='__main__':main()
