"""Bounded, latest-only capture for optional low-lag live camera processing.

The producer owns the camera from open through release. Frames are never queued
by this class, recorded, or processed by the producer. A running inference may
finish on an older frame, but the next inference takes the newest available one.
"""
from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic

@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    received_at: float
    image: object

class LatestFrameReader:
    def __init__(self, capture_factory):
        self._factory=capture_factory
        self._cv=Condition()
        self._frame=None
        self._opened=False
        self._done=False
        self._stop=False
        self._error=None
        self._thread=None

    def start(self, timeout=5.0):
        if timeout<=0:raise ValueError("Camera startup timeout must be positive")
        with self._cv:
            if self._thread is not None:raise RuntimeError("Camera reader already started")
            self._thread=Thread(target=self._produce,name="latest-camera-frame",daemon=True)
            self._thread.start()
            ready=self._cv.wait_for(lambda:self._opened or self._done,timeout)
            if not ready:
                self._stop=True
                self._cv.notify_all()
                raise TimeoutError("Camera did not open before the startup timeout")
            if not self._opened:
                raise RuntimeError("Cannot open source. Check camera permissions or camera index.") from self._error
        return self

    def _produce(self):
        cap=None
        try:
            cap=self._factory()
            if not cap.isOpened():raise RuntimeError("Cannot open camera")
            with self._cv:
                self._opened=True
                self._cv.notify_all()
            sequence=0
            while True:
                with self._cv:
                    if self._stop:return
                ok,frame=cap.read()
                received=monotonic()
                if not ok:return
                if frame is None:raise RuntimeError("Camera returned an empty frame")
                sequence+=1
                # Some capture backends reuse their buffers.
                owned=frame.copy()
                with self._cv:
                    if self._stop:return
                    self._frame=CapturedFrame(sequence,received,owned)
                    self._cv.notify_all()
        except Exception as exc:
            with self._cv:self._error=exc
        finally:
            if cap is not None:
                try:cap.release()
                except Exception as exc:
                    with self._cv:
                        if self._error is None:self._error=exc
            with self._cv:
                self._done=True
                self._cv.notify_all()

    def read(self, after_sequence=0, timeout=5.0):
        """Return a new frame, None on clean end; never repeat a consumed one."""
        if timeout<=0:raise ValueError("Frame timeout must be positive")
        with self._cv:
            if self._thread is None:raise RuntimeError("Camera reader is not started")
            ready=self._cv.wait_for(lambda:self._done or self._stop or (
                self._frame is not None and self._frame.sequence>after_sequence),timeout)
            if not ready:raise TimeoutError("No new camera frame before timeout")
            if self._stop:return None
            if self._frame is not None and self._frame.sequence>after_sequence:return self._frame
            if self._error is not None:raise RuntimeError("Camera reader failed") from self._error
            return None

    def close(self, timeout=2.0):
        """Stop and wait briefly. Do not call release concurrently with read."""
        with self._cv:
            self._stop=True
            self._cv.notify_all()
            thread=self._thread
        if thread is not None:thread.join(max(0.,timeout))
        return thread is None or not thread.is_alive()
