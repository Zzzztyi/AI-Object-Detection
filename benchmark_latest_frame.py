"""Reproduce an illustrative buffered-camera latency test without camera hardware.

A simulated 30 FPS source has an eight-frame FIFO. The consumer takes 100 ms
per frame (sleep, not model inference). Measures source timestamp to result.
This does not measure a physical Mac camera, device FPS or model accuracy.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from statistics import median
from threading import Condition,Thread
from time import monotonic,sleep

from latest_frame import LatestFrameReader

@dataclass(frozen=True)
class SimFrame:
    sequence:int
    produced_at:float
    def copy(self):return self

class BufferedSource:
    def __init__(self,fps=30,capacity=8):
        self.interval=1/fps
        self.frames=deque(maxlen=capacity)
        self.cv=Condition();self.stop=False
        self.worker=Thread(target=self._produce,daemon=True)
        self.worker.start()
    def isOpened(self):return True
    def _produce(self):
        start=monotonic();n=0
        while True:
            with self.cv:
                if self.stop:return
                due=start+n*self.interval
                delay=due-monotonic()
                if delay>0:
                    self.cv.wait(delay);continue
                n+=1
                self.frames.append(SimFrame(n,monotonic()))
                self.cv.notify_all()
    def read(self):
        with self.cv:
            self.cv.wait_for(lambda:self.frames or self.stop)
            if not self.frames:return False,None
            return True,self.frames.popleft()
    def release(self):
        with self.cv:
            self.stop=True;self.cv.notify_all()
        self.worker.join(1)

def trial(latest,frames,processing_s,fps,capacity):
    make=lambda:BufferedSource(fps,capacity)
    reader=LatestFrameReader(make).start() if latest else None
    source=None if latest else make()
    ages=[];dispatch=[];numbers=[];after=0
    try:
        for _ in range(frames):
            if reader:
                item=reader.read(after)
                if item is None:raise RuntimeError("Simulated source ended")
                after=item.sequence;frame=item.image
            else:
                ok,frame=source.read()
                if not ok:raise RuntimeError("Simulated source ended")
            dispatch.append(1000*(monotonic()-frame.produced_at))
            sleep(processing_s)
            ages.append(1000*(monotonic()-frame.produced_at));numbers.append(frame.sequence)
    finally:
        if reader:
            if not reader.close():raise RuntimeError("Simulated source did not stop")
        else:source.release()
    return {'processed':len(numbers),'last_source_sequence':numbers[-1],
            'source_sequence_gaps':sum(b-a-1 for a,b in zip(numbers,numbers[1:])),
            'median_dispatch_age_ms':median(dispatch),'median_result_age_ms':median(ages),
            'max_result_age_ms':max(ages)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--frames',type=int,default=20)
    a=p.parse_args()
    if a.repeats<1 or a.frames<2:p.error("repeats >=1 and frames >=2 required")
    data={'simulation':{'fps':30,'buffer_capacity':8,'consumer_delay_ms':100,'frames_per_trial':a.frames,'repeats':a.repeats},'fifo':[],'latest':[]}
    for n in range(a.repeats):
        for label,latest in (('fifo',False),('latest',True)) if n%2==0 else (('latest',True),('fifo',False)):
            data[label].append(trial(latest,a.frames,.1,30,8))
    data['median_across_trials']={k:{metric:round(median(x[metric] for x in data[k]),2) for metric in data[k][0]} for k in ('fifo','latest')}
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
