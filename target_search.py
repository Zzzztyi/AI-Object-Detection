"""User-directed search inside the current image, separate from scene counting.

Native matches remain unchanged. Text-model boxes are additional candidates,
never automatically confirmed or inserted into broad scene detections.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import unicodedata
from vision_runtime import Detection, Settings, high_accuracy_settings, iou

NATIVE_THRESHOLD=.35
TEXT_THRESHOLD=.45
DEDUP_IOU=.35

# Explicit label equivalence only. A narrower attribute phrase is not silently
# translated into a broad class (e.g. "black comb" is not just "comb").
_ALIASES=(
    ('mobile phone',('cell phone','mobile phone','phone','smartphone','手机')),
    ('eyeglasses',('glasses','eyeglasses','spectacles','眼镜')),
    ('pen or pencil',('pen/pencil','pen or pencil','笔')),
    ('computer mouse',('mouse','computer mouse','鼠标')),
    ('headphones',('head phone','headphones','头戴式耳机')),
    ('remote control',('remote','remote control','遥控器')),
    ('toothbrush',('toothbrush','牙刷')),
    ('wristwatch',('watch','wristwatch','手表')),
    ('hair comb',('comb','hair comb','梳子')),
    ('eraser',('eraser','橡皮','橡皮擦')),
    ('book',('book','书','书本')),
    ('keyboard',('keyboard','computer keyboard','键盘')),
    ('cup',('cup','coffee cup','杯子')),
    ('bottle',('bottle','水瓶','瓶子')),
)

def normalise(text:str)->str:
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())

@dataclass(frozen=True)
class TargetQuery:
    text:str
    prompt:str
    aliases:frozenset[str]

@dataclass(frozen=True)
class TargetEvidence:
    detection:Detection
    source:str


def parse_query(text:str)->TargetQuery:
    if not isinstance(text,str):raise ValueError('Enter a single object name or short English phrase.')
    value=normalise(text)
    if not value or len(value)>80 or any(ch in text for ch in ',;\n\r'):
        raise ValueError('Enter a single object name or short English phrase (up to 80 characters).')
    for prompt,aliases in _ALIASES:
        names=frozenset(normalise(n) for n in aliases)
        if value in names:return TargetQuery(value,prompt,names)
    if any('\u4e00'<=ch<='\u9fff' for ch in value):
        raise ValueError('For a custom phrase, enter its English object name. Common Chinese names such as 手机 and 眼镜 are supported.')
    if not any(ch.isalpha() for ch in value):
        raise ValueError('Enter an object name rather than only numbers or punctuation.')
    return TargetQuery(value,value,frozenset([value]))


def scene_targets(detections:list[Detection],query:TargetQuery,threshold=NATIVE_THRESHOLD):
    return [TargetEvidence(d,'Scene match') for d in detections if normalise(d.label) in query.aliases and d.confidence>=threshold]


def larger_model_targets(detections:list[Detection],query:TargetQuery)->list[TargetEvidence]:
    """Filter independent fixed-threshold review boxes by exact native aliases only."""
    return [TargetEvidence(e.detection,'Larger-model match (unconfirmed)')
            for e in scene_targets(detections,query,high_accuracy_settings().confidence)]


def prompt_settings(query:TargetQuery)->Settings:
    return Settings('yoloe-26s-seg.pt',(query.prompt,),TEXT_THRESHOLD)


def add_text_candidates(scene:list[TargetEvidence],text_detections:list[Detection],query:TargetQuery,
                        threshold:float=TEXT_THRESHOLD,overlap:float=DEDUP_IOU)->list[TargetEvidence]:
    """Retain scene boxes, add distinct target candidates without score fusion."""
    if not 0<overlap<=1 or not .05<=threshold<=.95:raise ValueError('Invalid search settings')
    out=list(scene)
    for d in sorted(text_detections,key=lambda d:-d.confidence):
        if d.confidence<threshold or normalise(d.label)!=normalise(query.prompt):continue
        if any(iou(d.box,e.detection.box)>=overlap for e in out):continue
        out.append(TargetEvidence(d,'Text candidate (unconfirmed)'))
    return out


def display_targets(evidence:list[TargetEvidence])->list[Detection]:
    prefix={'Scene match':'Scene: ','Larger-model match (unconfirmed)':'Larger model: '}
    return [replace(e.detection,label=prefix.get(e.source,'Candidate: ')+e.detection.label) for e in evidence]
