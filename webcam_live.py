"""Live webcam or recorded video detection with labels, counts, snapshots and CSV export."""
from pathlib import Path
from collections import deque
from time import perf_counter,monotonic
import argparse,csv
import cv2
from vision_runtime import MODES,settings,Detector,BoxSmoother,annotate,high_accuracy_settings
from target_search import parse_query,scene_targets,prompt_settings,add_text_candidates,display_targets,larger_model_targets,deep_prompt_settings,add_deep_candidates,deep_supported
from latest_frame import LatestFrameReader
from snapshot_cache import SnapshotCache,snapshot_key
from live_metrics import LiveMetrics,write_metrics
# Expanded detector is lazy: no transformers or secondary weights in the ordinary loop.
def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=list(MODES),default='everyday')
    p.add_argument('--objects',help='Comma-separated custom labels, broad mode only')
    p.add_argument('--source',default='0',help='Camera index or local video path')
    p.add_argument('--confidence',type=float,default=None)
    p.add_argument('--device',choices=['cpu','mps'],default=None)
    p.add_argument('--find',help='Optional current-view target; English or supported Chinese name/color phrase, Everyday mode only (F checks a paused frame with text model)')
    p.add_argument('--deep-search',action='store_true',help='With --find, optionally run the larger text model only when the paused F check returns no targets')
    p.add_argument('--smooth',action='store_true',help='Optional smoothing of high-overlap matches')
    p.add_argument('--latest-frame',action='store_true',help='Camera only: prefer the newest available frame instead of processing a capture backlog')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--output',type=Path,help='Write annotated MP4 video')
    p.add_argument('--csv',type=Path,help='Write per-frame detections')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--benchmark-json',type=Path,help='Save a headless performance-only JSON report (no image/video export; refuses overwrite)')
    p.add_argument('--benchmark-warmup',type=int,default=5,help='Initial analyzed frames excluded from warm summary (default 5, benchmark only)')
    p.add_argument('--capture-dir',type=Path,default=Path('runs/captures'))
    a=p.parse_args()
    if a.confidence is not None and not .05<=a.confidence<=.95:p.error('confidence must be .05-.95')
    if a.max_frames<0:p.error('max-frames must be nonnegative')
    if a.headless and a.source.isdigit() and not a.max_frames:p.error('headless camera requires --max-frames')
    if a.output and a.output.suffix.lower()!='.mp4':p.error('--output must be .mp4')
    if a.latest_frame and not a.source.isdigit():p.error('--latest-frame requires a camera index; video files keep every frame')
    if a.latest_frame and a.output:p.error('--latest-frame cannot write constant-rate video because it may skip frames')
    if a.deep_search and a.find is None:p.error('--deep-search requires --find')
    if a.benchmark_warmup<0:p.error('--benchmark-warmup must be nonnegative')
    if a.benchmark_json is None and a.benchmark_warmup!=5:p.error('--benchmark-warmup requires --benchmark-json')
    if a.benchmark_json is not None:
        if not a.headless:p.error('--benchmark-json requires --headless')
        if a.output or a.csv or a.find is not None:p.error('--benchmark-json does not combine with --output, --csv or --find')
        if a.benchmark_json.suffix.lower()!='.json':p.error('--benchmark-json must end in .json')
        if a.benchmark_json.exists():p.error('--benchmark-json refuses to overwrite an existing file')
        if a.max_frames and a.max_frames<=a.benchmark_warmup:p.error('--max-frames must exceed --benchmark-warmup for a benchmark')
    if a.find is not None:
        if a.mode!='everyday':p.error('--find requires Everyday mode')
        try:a.target=parse_query(a.find)
        except ValueError as exc:p.error(str(exc))
    else:a.target=None
    return a
def target_overlay(view,detections,query,*,detail=False):
    """Draw only current scene matches; never modify or persist the detection list."""
    if query is None:return view
    matches=larger_model_targets(detections,query) if detail else scene_targets(detections,query)
    h,w=view.shape[:2]
    for e in matches:
        x,y,X,Y=e.detection.box
        a=(max(0,min(w-1,round(x))),max(0,min(h-1,round(y))))
        b=(max(0,min(w-1,round(X))),max(0,min(h-1,round(Y))))
        cv2.rectangle(view,a,b,(0,244,255),3)
    label=(f"TARGET: {query.prompt} | {len(matches)} larger-model match(es)" if detail else f"TARGET: {query.prompt} | {len(matches)} scene match(es) | Pause, F: check")
    scale=.48 if w<800 else .6
    tw,th=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0]
    cv2.rectangle(view,(0,max(0,h-th-15)),(min(w-1,tw+14),h-1),(20,25,27),-1)
    cv2.putText(view,label,(6,max(th,h-7)),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,244,255),1,cv2.LINE_AA)
    return view

def main():
    a=parse_args();profile=settings(a.mode,a.objects)
    confidence=profile.confidence if a.confidence is None else a.confidence
    detector=Detector(profile,a.device)
    benchmark_path=getattr(a,'benchmark_json',None)
    metrics=LiveMetrics(getattr(a,'benchmark_warmup',5)) if benchmark_path is not None else None
    reader=None;capture=None
    if a.latest_frame:
        reader=LatestFrameReader(lambda:cv2.VideoCapture(int(a.source)))
        try:reader.start()
        except Exception:reader.close();raise
    else:
        capture=cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
        if not capture.isOpened():
            capture.release();raise RuntimeError('Cannot open source. Check camera permissions or video path.')
    smooth=a.smooth;smoother=BoxSmoother();fps_window=deque(maxlen=20)
    writer=log=None;frames=0;paused=False;view=None;frame=None;dets=[];text_model=None;deep_model=None;detail_model=None;expanded_model=None;check_open=False;detail_open=False;expanded_open=False
    source_sequence=0;skipped=0;frame_age_ms=None
    review_caches={name:SnapshotCache() for name in ("native_x","text_s","text_x","expanded")}
    def clear_reviews():
        for cache in review_caches.values():cache.clear()
    def paused_predictions(slot,model,profile):
        # Raw current pixels and frame identity: only computed for explicit paused checks.
        key=snapshot_key(frame.tobytes(),f"Paused frame {frames} {frame.shape} {frame.dtype}",profile,profile.confidence,a.device,model)
        return review_caches[slot].detect(key,lambda:model.detect(frame))
    check_window="AI Vision | Paused-frame target check"
    detail_window="AI Vision | Paused-frame larger-model recheck"
    expanded_window="AI Vision | Paused-frame extra categories"
    def close_check():
        nonlocal check_open,detail_open,expanded_open
        if check_open:
            try:cv2.destroyWindow(check_window)
            except cv2.error:pass
            check_open=False
        if detail_open:
            try:cv2.destroyWindow(detail_window)
            except cv2.error:pass
            detail_open=False
        if expanded_open:
            try:cv2.destroyWindow(expanded_window)
            except cv2.error:pass
            expanded_open=False
    try:
        if a.csv:
            a.csv.parent.mkdir(parents=True,exist_ok=True)
            log=a.csv.open('w',newline='');csv_writer=csv.writer(log)
            csv_writer.writerow(['Frame','Object','Confidence','XMin','YMin','XMax','YMax'])
        while True:
            if not paused:
                sample_start=perf_counter() if metrics is not None else None
                if reader is not None:
                    newest=reader.read(source_sequence)
                    if newest is None:break
                    skipped+=max(0,newest.sequence-source_sequence-1)
                    source_sequence=newest.sequence;frame=newest.image
                else:
                    ok,frame=capture.read()
                    if not ok:break
                t=perf_counter()
                dets=detector.detect(frame,confidence)
                if smooth:dets=smoother.update(dets)
                processing_seconds=perf_counter()-t
                fps_window.append(processing_seconds)
                fps=len(fps_window)/max(sum(fps_window),1e-9)
                if reader is not None:frame_age_ms=1000*(monotonic()-newest.received_at)
                view=target_overlay(annotate(frame,dets,dashboard=True,mode=a.mode,confidence=confidence,fps=fps,smooth=smooth,frame_age_ms=frame_age_ms,skipped=skipped if reader is not None else None),dets,a.target)
                frames+=1
                if metrics is not None:
                    metrics.record(sample_start,perf_counter(),processing_seconds,frame_age_ms,frame.shape[1],frame.shape[0])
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
            if paused:view=target_overlay(annotate(frame,dets,dashboard=True,mode=a.mode,confidence=confidence,paused=True,smooth=smooth),dets,a.target)
            cv2.imshow('AI Vision | Everyday Detection',view)
            key=cv2.waitKey(1 if not paused else 40)&0xff
            if key==ord('q'):break
            elif key in (ord('+'),ord('='),ord('-')):
                confidence=max(.05,min(.95,round(confidence+(-.05 if key==ord('-') else .05),2)))
                smoother.reset();close_check()
                if paused:dets=detector.detect(frame,confidence)
            elif key==ord('p'):
                paused=not paused
                clear_reviews()
                if not paused:close_check()
            elif key==ord('d') and a.mode=='everyday':
                if not paused:print('Pause the current frame with P before the larger-model recheck.',flush=True)
                else:
                    try:
                        start=perf_counter()
                        if detail_model is None:detail_model=Detector(high_accuracy_settings(),a.device)
                        review=paused_predictions("native_x",detail_model,high_accuracy_settings())
                        detail=target_overlay(annotate(frame,review,dashboard=True,mode='larger model recheck',confidence=high_accuracy_settings().confidence,paused=True),review,a.target,detail=True)
                        close_check()
                        cv2.imshow(detail_window,detail);detail_open=True
                        print(f'Larger-model recheck: {len(review)} independent predictions in {perf_counter()-start:.2f}s including any cache lookup; original scene and export unchanged.',flush=True)
                    except Exception as exc:print(f'Optional larger-model recheck could not run: {exc}. Broad scene remains available.',flush=True)
            elif key==ord('e') and a.mode=='everyday':
                if not paused:print('Pause the current frame with P before the optional extra-category scan.',flush=True)
                else:
                    try:
                        start=perf_counter()
                        from expanded_detection import ExpandedDetector,expanded_settings
                        if expanded_model is None:expanded_model=ExpandedDetector(a.device)
                        extra_profile=expanded_settings()
                        review=paused_predictions("expanded",expanded_model,extra_profile)
                        detail=annotate(frame,review,dashboard=True,mode='extra categories',confidence=extra_profile.confidence,paused=True)
                        close_check()
                        cv2.imshow(expanded_window,detail);expanded_open=True
                        print(f'Extra-category scan: {len(review)} independent predictions in {perf_counter()-start:.2f}s including any initialization or cache lookup; original scene and export unchanged.',flush=True)
                    except Exception as exc:print(f'Optional extra-category scan could not run: {exc}. Broad scene remains available.',flush=True)
            elif key==ord('f') and a.target is not None:
                if not paused:print('Pause the current frame with P before checking the target.',flush=True)
                else:
                    try:
                        if text_model is None:text_model=Detector(prompt_settings(a.target),a.device)
                        evidence=add_text_candidates(scene_targets(dets,a.target),paused_predictions("text_s",text_model,prompt_settings(a.target)),a.target)
                        if getattr(a,'deep_search',False) and not evidence and not deep_supported(a.target):
                            print('Deep contrastive check supports selected exact object names only. Ordinary check remains available.',flush=True)
                        if getattr(a,'deep_search',False) and not evidence and deep_supported(a.target):
                            try:
                                if deep_model is None:deep_model=Detector(deep_prompt_settings(a.target),a.device)
                                evidence=add_deep_candidates(evidence,paused_predictions("text_x",deep_model,deep_prompt_settings(a.target)),a.target)
                                print(f'Ordinary check empty; deep text check: {len(evidence)} unconfirmed candidate(s).',flush=True)
                            except Exception as exc:print(f'Optional deep text check could not run: {exc}. Broad scene remains available.',flush=True)
                        check=annotate(frame,display_targets(evidence))
                        label=f"Paused-frame check: {len(evidence)} result(s); text candidates unconfirmed"
                        cv2.putText(check,label,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,244,255),1,cv2.LINE_AA)
                        close_check();cv2.imshow(check_window,check);check_open=True
                        print(label,flush=True)
                    except Exception as exc:print(f'Optional target check could not run: {exc}. Broad scene remains available.',flush=True)
            elif key==ord('t'):smooth=not smooth;smoother.reset()
            elif key==ord('s') and view is not None:
                from datetime import datetime
                a.capture_dir.mkdir(parents=True,exist_ok=True)
                dest=a.capture_dir/f'capture_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.jpg'
                if not cv2.imwrite(str(dest),view):raise RuntimeError('Cannot save capture')
                print(f'Saved {dest}',flush=True)
    finally:
        clear_reviews()
        if reader is not None:
            if not reader.close():print('Camera read did not stop promptly; the capture worker will release the device when the backend returns.',flush=True)
        elif capture is not None:capture.release()
        if writer is not None:writer.release()
        if log is not None:log.close()
        if not a.headless:close_check();cv2.destroyAllWindows()
    if frames==0:raise RuntimeError('No video frames were read')
    if metrics is not None:
        backend=getattr(getattr(detector.model,'predictor',None),'device',None)
        backend=str(backend) if backend is not None else None
        if backend is not None and backend.split(':',1)[0] not in ('cpu','mps','cuda','xpu'):backend=None
        report=metrics.report(source_kind='camera' if a.source.isdigit() else 'recorded_video',
            latest_frame=reader is not None,skipped=skipped,model_weight=profile.weight,
            requested_device=a.device,resolved_device=backend,confidence=confidence,
            smoothing=smooth,max_frames=a.max_frames)
        write_metrics(benchmark_path,report)
        warm=report['warm_frames']
        if warm['count'] and warm['analyzed_fps_wall'] is not None and warm['processing_fps'] is not None:
            print(f"Benchmark report saved: {benchmark_path}; {warm['count']} warm analyzed frames, wall throughput {warm['analyzed_fps_wall']} FPS, processing throughput {warm['processing_fps']} FPS.",flush=True)
        else:
            print(f"Benchmark report saved: {benchmark_path}; no usable warm summary. See all-frame metrics.",flush=True)
    print(f'Processed {frames} frames',flush=True)
    if reader is not None:print(f'Latest-frame mode skipped {skipped} delivered frames before processing; CSV frame numbers count processed frames.',flush=True)
if __name__=='__main__':main()
