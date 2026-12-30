"""Optional, local current-frame object-category supplement.

No secondary model is imported, loaded or downloaded during ordinary detection.
Prepare the two pinned official models explicitly with this file's --prepare command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from vision_runtime import Detection, Settings, iou

PROJECT = Path(__file__).resolve().parent
PROFILE = PROJECT / "expanded_profile.json"


def profile_config() -> dict:
    """A single benchmark-frozen profile; no external code or arbitrary model input."""
    config = json.loads(PROFILE.read_text(encoding="utf-8"))
    if config["transformers"] != "4.57.1":
        raise ValueError("Unsupported expanded detector compatibility version")
    return config


def expanded_settings() -> Settings:
    config = profile_config()
    return Settings(config["model_repo"] + "@" + config["revision"],
                    tuple(config["targets"]), min(config["thresholds"].values()))


def model_directory(config: dict) -> Path:
    return PROJECT / ".expanded_models" / config["revision"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_assets(directory: Path, config: dict) -> bool:
    for name, entry in config["files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid model asset name")
        path = directory / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            return False
        if sha256(path) != entry["sha256"]:
            return False
    return True


def semantic_config(config: dict) -> dict:
    return {"model_repo": config["semantic_model_repo"], "revision": config["semantic_revision"],
            "files": config["semantic_files"]}


def prepare_model() -> tuple[Path, Path]:
    """One explicit, bounded official-checkpoint preparation action."""
    from huggingface_hub import snapshot_download
    config = profile_config()
    directories = []
    for entry in (config, semantic_config(config)):
        directory = model_directory(entry)
        if not validate_assets(directory, entry):
            snapshot_download(
                repo_id=entry["model_repo"], revision=entry["revision"],
                allow_patterns=list(entry["files"]), local_dir=str(directory),
                max_workers=2, etag_timeout=20,
            )
            if not validate_assets(directory, entry):
                raise RuntimeError("Optional model verification failed; do not load it.")
        directories.append(directory)
    return tuple(directories)


def token_spans(tokenizer, input_ids: list[int], words: list[str]) -> list[list[int]]:
    """Map each explicit phrase to its own token positions, never decode mixed labels."""
    spans = []
    offset = 1
    for word in words:
        ids = tokenizer(word, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("Empty token span in fixed vocabulary")
        start = next((i for i in range(offset, len(input_ids)-len(ids)+1)
                      if input_ids[i:i+len(ids)] == ids), None)
        if start is None:
            raise ValueError("Fixed vocabulary was truncated or token mapping changed")
        spans.append(list(range(start, start+len(ids))))
        offset = start + len(ids)
    return spans


def suppress_candidates(raw: list[Detection], threshold: float,
                        conflict_iou: float) -> list[Detection]:
    """Frozen same-class and near-identical mutually-exclusive label suppression."""
    selected = []
    for q in sorted(raw, key=lambda d: -d.confidence):
        if q.confidence < threshold:
            continue
        if any((p.label == q.label and iou(p.box, q.box) >= .5) or
               (p.label != q.label and iou(p.box, q.box) >= conflict_iou) for p in selected):
            continue
        selected.append(q)
    return selected


def crop_views(image, box):
    """The frozen tight and 15% padded crops, clipped to the image."""
    x, y, X, Y = box
    w, h = image.size
    views = []
    for pad in (0., .15):
        dx, dy = (X-x)*pad, (Y-y)*pad
        bounds = (max(0, math.floor(x-dx)), max(0, math.floor(y-dy)),
                  min(w, math.ceil(X+dx)), min(h, math.ceil(Y+dy)))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            return []
        views.append(image.crop(bounds))
    return views


def semantic_accept(config, label, score, margins):
    """Detector threshold or two independently cropped semantic comparisons."""
    direct = {k.lower(): v for k,v in config["direct_thresholds"].items()}
    return ((label in direct and score >= direct[label]) or
            (len(margins) == 2 and min(margins) >= config["semantic_margin_threshold"]))


class ExpandedDetector:
    """Independent supplemental predictions on one BGR frame; all inputs remain local."""
    def __init__(self, device: str | None = None):
        self.config = profile_config()
        directory = model_directory(self.config)
        semantic = semantic_config(self.config)
        semantic_dir = model_directory(semantic)
        if not validate_assets(directory, self.config) or not validate_assets(semantic_dir, semantic):
            raise RuntimeError("Prepare the optional model first: "
                               "python -m pip install -r requirements-expanded.txt "
                               "&& python expanded_detection.py --prepare")
        import torch
        import transformers
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, AutoModel
        if transformers.__version__ != self.config["transformers"]:
            raise RuntimeError("Install the pinned optional requirements-expanded.txt")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(directory), local_files_only=True, use_safetensors=True,
            trust_remote_code=False).eval()
        self.semantic_processor = AutoProcessor.from_pretrained(
            str(semantic_dir), local_files_only=True, trust_remote_code=False, use_fast=True)
        self.semantic_model = AutoModel.from_pretrained(
            str(semantic_dir), local_files_only=True, use_safetensors=True,
            trust_remote_code=False).cpu().eval()
        self.semantic_terms = list(self.config["semantic_targets"]) + self.config["semantic_confusers"]
        with torch.inference_mode():
            text = self.semantic_processor(
                text=["a photo of "+x+"." for x in self.semantic_terms],
                padding="max_length", truncation=True, max_length=64, return_tensors="pt")
            self.semantic_embeddings = torch.nn.functional.normalize(
                self.semantic_model.get_text_features(**text), dim=-1)
        self.device = "cpu"
        # The two-model profile was validated on CPU. Preserve ordinary MPS
        # inference and run this separate, on-demand review on the tested CPU path.
        self.model.to("cpu")

    def _infer(self, frame) -> list[Detection]:
        import cv2
        from PIL import Image
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("Expected a non-empty BGR image")
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        w, h = rgb.size
        terms = list(self.config["targets"]) + self.config["confusers"]
        inputs = self.processor(images=rgb, text=[terms], return_tensors="pt",
                                size=self.config["size"])
        ids = inputs["input_ids"][0].tolist()
        spans = token_spans(self.processor.tokenizer, ids, terms)
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs)
            probs = output.logits[0].sigmoid()
            scores_by_class = self.torch.stack(
                [probs[:, idx].mean(-1) for idx in spans], dim=-1)
            scores, classes = scores_by_class.max(-1)
            cx, cy, bw, bh = output.pred_boxes[0].unbind(-1)
            boxes = self.torch.stack(((cx-bw/2)*w, (cy-bh/2)*h,
                                      (cx+bw/2)*w, (cy+bh/2)*h), dim=-1)
        raw = []
        for box, score, index in zip(boxes.cpu().tolist(), scores.cpu().tolist(),
                                     classes.cpu().tolist()):
            label = self.config["targets"].get(terms[index])
            if label is not None:
                raw.append(Detection(label.lower(), float(score), tuple(box)))
        proposals = suppress_candidates(raw, min(self.config["thresholds"].values()),
                                        self.config["conflict_iou"])
        views, valid = [], []
        for pred in proposals:
            crops = crop_views(rgb, pred.box)
            if len(crops) == 2:
                views.extend(crops)
                valid.append(pred)
        similarities = []
        for start in range(0, len(views), 16):
            with self.torch.inference_mode():
                features = self.semantic_model.get_image_features(
                    **self.semantic_processor(images=views[start:start+16], return_tensors="pt"))
                norm = self.torch.nn.functional.normalize(features, dim=-1)
                similarities.extend((norm @ self.semantic_embeddings.T).cpu().tolist())
        results = []
        semantic_targets = self.config["semantic_targets"]
        for i, pred in enumerate(valid):
            ti = next(k for k, term in enumerate(self.semantic_terms)
                      if semantic_targets.get(term, "").lower() == pred.label)
            margins = []
            for j in range(2):
                values = similarities[2*i+j]
                margins.append(values[ti]-max(v for k,v in enumerate(values) if k != ti))
            if semantic_accept(self.config, pred.label, pred.confidence, margins):
                results.append(pred)
        return results

    def detect(self, frame) -> list[Detection]:
        return self._infer(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.parse_args()
    print(f"Verified optional model at {prepare_model()}")
