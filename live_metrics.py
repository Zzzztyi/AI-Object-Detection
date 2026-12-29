"""Opt-in headless performance report with no images or object histories."""
from __future__ import annotations
from dataclasses import dataclass
from importlib.metadata import version,PackageNotFoundError
from math import isfinite
from pathlib import Path
from statistics import mean
import json,platform

def _percentile(values:list[float],q:float)->float:
    ordered=sorted(values);p=q*(len(ordered)-1);i=int(p);j=min(i+1,len(ordered)-1)
    return ordered[i]+(ordered[j]-ordered[i])*(p-i)

def _stats(values:list[float])->dict|None:
    if not values:return None
    return {"mean":round(mean(values),3),"p50":round(_percentile(values,.5),3),
            "p95":round(_percentile(values,.95),3),"max":round(max(values),3)}

@dataclass(frozen=True)
class FrameSample:
    start:float
    end:float
    processing_seconds:float
    age_ms:float|None
    width:int
    height:int

class LiveMetrics:
    """Only created for requested headless benchmark mode."""
    def __init__(self,warmup:int):
        if warmup<0:raise ValueError("Benchmark warmup cannot be negative")
        self.warmup=warmup
        self.samples:list[FrameSample]=[]

    def record(self,start:float,end:float,processing_seconds:float,age_ms:float|None,width:int,height:int)->None:
        if not all(isfinite(x) for x in (start,end,processing_seconds)) or end<start or processing_seconds<0:
            raise ValueError("Invalid benchmark timing")
        if age_ms is not None and (not isfinite(age_ms) or age_ms<0):raise ValueError("Invalid capture age")
        if width<1 or height<1:raise ValueError("Invalid frame dimensions")
        if self.samples and start<self.samples[-1].end:raise ValueError("Overlapping benchmark samples")
        self.samples.append(FrameSample(start,end,processing_seconds,age_ms,width,height))

    @staticmethod
    def _summarize(samples:list[FrameSample])->dict:
        if not samples:
            return {"count":0,"wall_seconds":None,"analyzed_fps_wall":None,"processing_fps":None,
                    "processing_ms":None,"capture_read_to_inference_result_ms":None}
        wall=samples[-1].end-samples[0].start
        proc=sum(s.processing_seconds for s in samples)
        ages=[s.age_ms for s in samples if s.age_ms is not None]
        return {"count":len(samples),"wall_seconds":round(wall,4),
                "analyzed_fps_wall":round(len(samples)/wall,3) if wall>0 else None,
                "processing_fps":round(len(samples)/proc,3) if proc>0 else None,
                "processing_ms":_stats([s.processing_seconds*1000 for s in samples]),
                "capture_read_to_inference_result_ms":_stats(ages)}

    def report(self,*,source_kind:str,latest_frame:bool,skipped:int,model_weight:str,
               requested_device:str|None,resolved_device:str|None,confidence:float,smoothing:bool,max_frames:int)->dict:
        if not self.samples:raise ValueError("No analyzed frames available")
        if source_kind not in ("camera","recorded_video") or skipped<0:raise ValueError("Invalid benchmark source")
        if latest_frame and source_kind!="camera":raise ValueError("Latest-frame mode requires a camera")
        if any((s.age_ms is None)==latest_frame for s in self.samples):
            raise ValueError("Capture ages only apply to latest-frame mode and must be available there")
        warm=self.samples[min(self.warmup,len(self.samples)):]
        def installed(package):
            try:return version(package)
            except PackageNotFoundError:return None
        return {
          "schema_version":1,
          "source_kind":source_kind,
          "capture_policy":"latest_frame" if latest_frame else "sequential",
          "model":model_weight,
          "requested_device":requested_device or "auto",
          "detector_reported_device":resolved_device,
          "environment":{"os":platform.system(),"machine":platform.machine(),"python":platform.python_version(),
                         "torch":installed("torch"),"ultralytics":installed("ultralytics")},
          "settings":{"confidence":confidence,"smoothing":smoothing,"requested_max_frames":max_frames,
                      "requested_warmup_frames":self.warmup},
          "frames":{"analyzed":len(self.samples),"discarded_from_warm_summary":min(self.warmup,len(self.samples)),
                    "warm_analyzed":len(warm),"skipped_delivered":skipped if latest_frame else None,
                    "source_sizes":[{"width":w,"height":h} for w,h in sorted({(s.width,s.height) for s in self.samples})]},
          "all_frames":self._summarize(self.samples),
          "warm_frames":self._summarize(warm),
          "measurement_scope":[
            "Headless current-frame analysis only. No images, object detections, camera identifiers or source file paths are saved.",
            "Processing time includes detector inference and optional smoothing. Wall throughput includes frame reading, processing and annotation; model construction and capture initialization are excluded.",
            "Warm summary omits the requested initial analyzed frames. A null value means unavailable or no warm samples.",
            "Latest-frame capture age starts at completion of the backend read and ends at inference result, not at the physical sensor and not at screen display. Skipped frames count delivered frames only.",
            "Reported device is the detector backend report, not a guarantee that all operations ran on that device."
          ]
        }

def write_metrics(path:Path,report:dict)->None:
    """Explicit report only; refuse to overwrite an existing file."""
    path=Path(path)
    if path.suffix.lower()!=".json":raise ValueError("Benchmark report must use .json")
    content=json.dumps(report,indent=2,allow_nan=False)+"\n"
    path.parent.mkdir(parents=True,exist_ok=True)
    created=False
    try:
        with path.open("x",encoding="utf-8") as handle:
            created=True;handle.write(content)
    except Exception:
        if created:path.unlink(missing_ok=True)
        raise
