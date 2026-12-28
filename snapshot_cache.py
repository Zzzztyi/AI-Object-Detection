"""One current-view detection result per UI session, never shared or stored on disk."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Callable
from vision_runtime import Detection,Settings

@dataclass(frozen=True)
class SnapshotKey:
    content_sha256:str
    source:str
    profile:Settings
    confidence:float
    device:str|None
    model_instance:int

def snapshot_key(content:bytes,source:str,profile:Settings,confidence:float,device:str|None,model)->SnapshotKey:
    """Hash exact encoded image bytes, with model identity and all inference settings."""
    return SnapshotKey(hashlib.sha256(content).hexdigest(),source,profile,confidence,device,id(model))

class SnapshotCache:
    def __init__(self):
        self._key:SnapshotKey|None=None
        self._result:tuple[Detection,...]=()

    def clear(self)->None:
        self._key=None;self._result=()

    def detect(self,key:SnapshotKey,infer:Callable[[],list[Detection]])->list[Detection]:
        if self._key==key:
            return list(self._result)
        # Old results never survive an unsuccessful inference on a new frame/settings.
        self.clear()
        result=tuple(infer())
        self._key=key;self._result=result
        return list(result)
