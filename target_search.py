"""User-directed search inside the current image, separate from scene counting.

Native matches remain unchanged. Text-model boxes are additional candidates,
never automatically confirmed or inserted into broad scene detections.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import unicodedata
from target_translation import translate_target
from vision_runtime import Detection, Settings, high_accuracy_settings, iou

NATIVE_THRESHOLD=.35
TEXT_THRESHOLD=.45
DEEP_TEXT_THRESHOLD=.40
# Fixed visually related alternatives; only the exact requested target can be returned.
_DEEP_COMPETITORS={'calculator': ('mobile phone', 'remote control', 'telephone', 'computer keyboard'),
 'computer mouse': ('remote control',
                    'mobile phone',
                    'computer trackpad',
                    'small electronic device'),
 'eraser': ('bar of soap', 'mobile phone', 'pencil sharpener', 'small rectangular box'),
 'eyeglasses': ('headphones', 'wristwatch', 'bracelet', 'drinking glass'),
 'globe': ('sports ball', 'basketball', 'spherical ornament', 'fruit'),
 'hair comb': ('hairbrush', 'toothbrush', 'pen or pencil', 'hair clip'),
 'headphones': ('earmuffs', 'eyeglasses', 'computer mouse', 'speaker'),
 'key': ('metal hook', 'scissors', 'screwdriver', 'padlock', 'metal clip'),
 'mobile phone': ('remote control', 'calculator', 'tablet', 'book', 'telephone'),
 'pen or pencil': ('toothbrush', 'screwdriver', 'hair comb', 'scissors'),
 'pencil case': ('eyeglasses case', 'wallet', 'handbag', 'book'),
 'remote control': ('mobile phone', 'calculator', 'telephone', 'computer mouse'),
 'stapler': ('tape dispenser', 'scissors', 'mobile phone', 'hole punch'),
 'tablet': ('laptop', 'computer monitor', 'mobile phone', 'book', 'digital photo frame'),
 'toothbrush': ('pen or pencil', 'hair comb', 'electric razor', 'paintbrush'),
 'wristwatch': ('bracelet', 'ring', 'wall clock', 'computer mouse')}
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
    ('calculator',('calculator','计算器')),
    ('globe',('globe','地球仪')),
    ('key',('key','钥匙')),
    ('stapler',('stapler','订书机')),
    ('tablet',('tablet','平板电脑')),
    ('pencil case',('pencil case','笔袋','文具盒')),
    ('book',('book','书','书本')),
    ('keyboard',('keyboard','computer keyboard','键盘')),
    ('cup',('cup','coffee cup','杯子')),
    ('bottle',('bottle','水瓶','瓶子')),
)

# Additional exact taxonomy spellings for the independent X review only.
# Ordinary scene matching and text prompts must remain unchanged.
_LARGER_NATIVE_LABELS = {'cutting board': ('cutting/chopping board',),
 'earphones': ('earphone',),
 'gloves': ('glove',),
 'grape': ('grapes',),
 'hair dryer': ('hair drier',),
 'headphones or earphones': ('head phone', 'headphones', 'earphone', 'earphones'),
 'pineapple': ('pine apple',),
 'soccer ball': ('soccer',),
 'trash can': ('trash bin/can',)}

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
    if not value or len(value)>80 or any(ch in text for ch in ',;\n\r') or any(ch in value for ch in ',;、'):
        raise ValueError('Enter a single object name or short English phrase (up to 80 characters).')
    for prompt,aliases in _ALIASES:
        names=frozenset(normalise(n) for n in aliases)
        if value in names:return TargetQuery(value,prompt,names)
    if any('\u4e00'<=ch<='\u9fff' for ch in value):
        translated=translate_target(value)
        if translated is None:
            raise ValueError('Use a supported Chinese object name, a known color plus object name, or a short English phrase. Unsupported descriptions are not simplified.')
        english=parse_query(translated)
        return TargetQuery(value,english.prompt,english.aliases)
    if not any(ch.isalpha() for ch in value):
        raise ValueError('Enter an object name rather than only numbers or punctuation.')
    return TargetQuery(value,value,frozenset([value]))


def scene_targets(detections:list[Detection],query:TargetQuery,threshold=NATIVE_THRESHOLD):
    return [TargetEvidence(d,'Scene match') for d in detections if normalise(d.label) in query.aliases and d.confidence>=threshold]


def larger_model_targets(detections:list[Detection],query:TargetQuery)->list[TargetEvidence]:
    """Filter independent fixed-threshold review boxes by exact native aliases only."""
    exact_query=replace(query,aliases=query.aliases|frozenset(_LARGER_NATIVE_LABELS.get(query.prompt,())))
    return [TargetEvidence(e.detection,'Larger-model match (unconfirmed)')
            for e in scene_targets(detections,exact_query,high_accuracy_settings().confidence)]


def prompt_settings(query:TargetQuery)->Settings:
    return Settings('yoloe-26s-seg.pt',(query.prompt,),TEXT_THRESHOLD)


def deep_supported(query:TargetQuery)->bool:
    return query.prompt in _DEEP_COMPETITORS


def deep_prompt_settings(query:TargetQuery)->Settings:
    """Fixed target-versus-confuser prompts for an optional empty-result check."""
    if not deep_supported(query):raise ValueError('Deep contrastive search supports selected exact everyday object names only.')
    return Settings('yoloe-26x-seg.pt',(query.prompt,*_DEEP_COMPETITORS[query.prompt]),DEEP_TEXT_THRESHOLD)


def add_deep_candidates(ordinary:list[TargetEvidence],text_detections:list[Detection],query:TargetQuery)->list[TargetEvidence]:
    """Do not modify or supplement any nonempty ordinary result."""
    if ordinary or not deep_supported(query):return list(ordinary)
    return [TargetEvidence(e.detection,'Deep text candidate (unconfirmed)')
            for e in add_text_candidates([],text_detections,query,threshold=DEEP_TEXT_THRESHOLD)]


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
    prefix={'Scene match':'Scene: ','Larger-model match (unconfirmed)':'Larger model: ','Deep text candidate (unconfirmed)':'Deep candidate: '}
    return [replace(e.detection,label=prefix.get(e.source,'Candidate: ')+e.detection.label) for e in evidence]
