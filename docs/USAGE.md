# AI Object Detection — Usage and evaluation guide

[← Project overview](../README.md)

Run all commands from the repository root. This guide preserves the full V1 usage instructions, evaluation evidence, and limitations.

A local computer-vision application for real-time webcam video and images. It combines a fast pretrained everyday-object detector with **on-demand high-detail inspection**, **extra-category review**, and **text-directed search** inside the current camera view.

Built with Python, Ultralytics YOLO/YOLOE, OpenCV and Streamlit. The project evaluates pretrained models and designs the inference workflow; it does not claim to train a new foundation model.

## Engineering approach

- **Fast everyday recognition:** YOLO26s Objects365 is the benchmark-selected general-purpose default (365 named classes; independently evaluated coverage is smaller).
- **Inspect when needed:** run the larger YOLO26x model on the same image or paused frame, keeping normal live inference fast.
- **Search by object name:** retain scene matches and optionally check a text prompt with YOLOE-S. If ordinary search is empty, a supported exact target can trigger YOLOE-X with competing lookalike prompts. Results stay separate and unconfirmed.
- **Expand specific categories on demand:** a pinned two-model detector + semantic crop verifier checks ten specific category names on the paused frame; seven have stronger held-out coverage. [Independent benchmark and limitations](../EXPANDED_CATEGORIES_BENCHMARK.md).
- **Keep the camera responsive:** an optional latest-only capture slot avoids processing a backlog of stale delivered frames. Recorded-video export retains its standard all-frame behavior.

```mermaid
flowchart TD
    A[Camera frame / image] --> B[Fast Everyday detector]
    B --> C[Scene boxes, labels, counts and export]
    A --> D[Current image / paused frame]
    D --> E[Optional native X recheck]
    D --> F[Optional text-directed search]
    D --> L[Optional extra-category detector + crop verifier]
    L --> J
    B --> F
    F --> G{Ordinary target result empty?}
    G -->|No| H[Keep ordinary target results]
    G -->|Yes, opt-in exact supported name| I[Contrastive text X check]
    G -->|Yes, disabled or unsupported| K[No target candidate]
    E --> J[Separate review predictions]
    H --> J
    I --> J
```

The optional review branches never overwrite normal scene detections or CSV counts. They work only on the image currently available, not on objects outside the camera view.

## Getting started

Clone this repository and install its pinned dependencies (or enter your existing checkout instead of cloning again):

```bash
git clone https://github.com/Zzzztyi/AI-Object-Detection.git
cd AI-Object-Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the local browser dashboard:

```bash
python -m streamlit run app.py
```

Or start the continuous live webcam detector:

```bash
python webcam_live.py
```

On Apple Silicon, the same camera command can use the Apple GPU:

```bash
python webcam_live.py --device mps
```

To update an existing clean checkout, close the running app and run `git pull --ff-only` in the project directory; reactivate the existing virtual environment before starting it again. You do not need to recreate the environment or download the entire repository.

The first use may download official pretrained weights. Use `--device cpu` if the Apple GPU backend is unsupported. Grant camera access in your operating system if needed. Physical Mac webcam speed has not yet been verified by the project's cloud evaluation.

### Optional extra-category review

The everyday detector and its ordinary dependencies stay unchanged. To enable the separate two-model review, run once in your existing activated environment:

```bash
python -m pip install -r requirements-expanded.txt
python expanded_detection.py --prepare
```

This downloads roughly 2.44 GB of official weights (plus processor files) and verifies pinned file hashes. Start the camera as usual, press **P** to pause and **E** to check the current frame. In the dashboard, use **Scan extra categories**. Results stay in a separate review window/table, not in the normal scene counts or CSV. The optional branch runs on CPU even if ordinary inference uses Apple MPS; initial loading and each new review can take several seconds. The same paused view is cached. [See the benchmark and limitations](../EXPANDED_CATEGORIES_BENCHMARK.md).

The supplemental vocabulary is coin, perfume, sewing machine, frying pan, swim cap, door handle, soap dispenser, adhesive tape, pencil case and measuring cup. Seven met the stronger per-category coverage criterion in the independent evaluation. This is an optional inspection, not an expansion of the continuously running detector's vocabulary.

### Text-directed recognition

Install the additional encoder dependency for open-vocabulary or text-prompt checks:

```bash
pip install https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip
```

A live example that highlights a target and enables the optional empty-result deep search:

```bash
python webcam_live.py --find "计算器" --deep-search
```

Both interfaces accept one short English query or a curated Chinese name. The parser supports 255 Simplified/Traditional Chinese entries and explicit color-plus-name phrases, for example `黑色梳子` → `black hair comb`. Unsupported Chinese descriptions are rejected rather than silently broadened. Attribute phrases use unconfirmed text candidates, not verified color recognition. Supported input names are **not** a claim of measured detection accuracy for every name.

### Web dashboard

Upload a JPG/PNG or take a still camera snapshot, then choose a model and confidence threshold. The dashboard shows an annotated image, object counts, detection coordinates and downloads. Browser camera snapshots are not continuous live video.

In Everyday mode:

| Optional control | What it does |
|---|---|
| **Scan extra categories** | Optional independently verified extra-category current-image check; prepare its two models first. |
| **Higher-accuracy image recheck** | Independent native X predictions on the same image at a fixed 0.45 threshold. |
| **Find an object in this image** | Exact scene-label matches and optional unconfirmed text-model candidates. |
| **Also recheck the exact object label with the larger model** | Separate exact-label native X target results including supported exact taxonomy spellings (e.g. glove/gloves); descriptive attributes are not inferred. |
| **Search more deeply only if ordinary target search is empty** | Compare selected exact everyday names against lookalikes using YOLOE-X only when the ordinary text check has completed without a target candidate. |

Same-image native and optional text inference are reused within the current UI session when image, model, inference settings and device are unchanged. Equivalent Chinese and English prompts share the same text result. Changing/removing the image, changing the canonical query, or a failed inference invalidates the appropriate cache. The caches do not store photo bytes or a detection history. Earlier actual dashboard checks reduced native inference calls from 4 to 1. In an actual four-submission calculator search with the deep option enabled, ordinary/deep text passes fell from 8 requested passes to 2 actual passes, with identical target/broad tables and metrics.

### Live webcam controls

| Control | Action |
|---|---|
| Q | Quit |
| + / - | Adjust confidence |
| P | Pause or resume the current frame |
| F | When paused with `--find`, run the optional text search; `--deep-search` enables the conditional fallback |
| D | When paused in Everyday mode, run the independent larger-model review |
| E | When paused in Everyday mode, run the optional extra-category review (prepare models first) |
| S | Save a requested frame |
| T | Toggle optional same-label box smoothing |

The normal live loop runs only the broad detector. Optional F/D/E review windows close on resume; repeated checks of the same paused frame reuse fixed-profile predictions and recompute the current scene matches. Every resume/new pause clears the optional review cache. In an actual six-frame recorded-video replay, five F presses resulted in two ordinary text and two conditional deep passes, and four D presses resulted in two native X passes across two distinct pauses. Repeated review images and standard CSV results were unchanged. This measures inference calls, not physical Mac latency. The first D review may download YOLO26x (about 115 MiB), and the first deep F check may download YOLOE-X (about 164 MiB). The confidence display represents a model score, not a calibrated correctness probability.

For a live camera where capture outpaces inference:

```bash
python webcam_live.py --latest-frame
```

This mode uses a bounded latest-only frame slot and may skip delivered frames. The overlay separates processing throughput, skipped delivered frames and result age after capture-read completion; these are not camera FPS or sensor-to-screen latency. P freezes the displayed image while the slot continues refreshing locally. No frames are saved unless requested. Latest-frame mode is camera-only and does not support constant-rate MP4 output.

For standard, all-frame recorded-video analysis and exports:

```bash
python webcam_live.py --source input.mp4 --headless --output annotated.mp4 --csv detections.csv
```

CSV frame numbers count analyzed frames. Smoothing matches only same-label, high-overlap boxes and never retains boxes missing from the current frame.


### Measure performance on your own computer

A headless benchmark can produce a shareable performance report **without saving images or detections**. For example, with a Mac camera and Apple GPU:

```bash
python webcam_live.py --source 0 --device mps --headless --max-frames 120 --benchmark-warmup 5 --benchmark-json runs/mac_vision.json
```

If MPS is unavailable, use `--device cpu`. To measure latest-frame mode, repeat under the same conditions with `--latest-frame` and a different JSON path. The report refuses to overwrite an existing file and cannot be combined with video/CSV export or target-review controls. The `runs/` directory is ignored by Git.

The report separates analyzed-frame wall-clock FPS (including frame reading and annotation) from detector/smoothing processing throughput, reports mean/P50/P95/max processing times, and provides all-frame and warm-frame summaries. Latest-frame mode also reports skipped delivered frames and backend-read-completion to inference-result age, **not** physical sensor-to-screen latency. Device is the detector backend's reported device; the report includes software versions and image dimensions without camera identifiers or source paths.

The reporting path was exercised with real pretrained inference on a six-frame recorded file (six analyzed, one excluded from the warm summary), and with paced OpenCV file delivery simulating a camera (three analyzed, three skipped, release confirmed). Standard recorded-video CSV output remained byte-identical. These are functionality checks; actual Mac camera measurements must come from a run on that Mac.

## Evaluation evidence

Each recognition comparison below uses its own frozen, audited holdout; the numbers are **one-to-one same-target source-box matches at IoU ≥ 0.50**, not pooled accuracy or official mAP. Source annotation coverage, sample selection and uncertainty are documented in the linked reports.

| Engineering question | Independent evidence | Report |
|---|---|---|
| Does the chosen fast Everyday detector improve on the original COCO baseline? | 131 photos, 534 references, 31 labels: **233 → 315** matches (43.6% → 59.0% recall); 29/31 labels matched at least once. | [Everyday model selection](../EVERYDAY_BENCHMARK.md) |
| Is X a better optional high-detail model than the previous L? | 233 photos, 452 references, 52 categories: **339 → 357** matches (75.0% → 79.0% recall); both had 0/17 assessed-label negative hits. | [Native X inspection](../NATIVE_X_BENCHMARK.md) |
| Do ordinary text candidates recover targets missed by scene filtering? | 129 query-image pairs, 114 photos, 61 references: **27 → 31** matches, unmatched predictions unchanged at 4. | [Target search](../TARGET_SEARCH_BENCHMARK.md) |
| Does an independent larger-model exact-label target review help? | 212 photos, 164 references: **63 → 78** matches; target-absent-query hits 1/95 → 0/95. | [Target detail](../TARGET_DETAIL_BENCHMARK.md) |
| Can exact native taxonomy alignment recover additional results in an independent X review? | 131 photos, 113 reference boxes selected for vocabulary gaps: **0 → 57** matches; 0/60 target-absent hits in both filters. | [Native X exact taxonomy](../NATIVE_X_ALIAS_BENCHMARK.md) |
| Can contrastive deep search recover empty ordinary queries without replacing existing matches? | 217 photos, 157 references: **80 → 100** matches (51.0% → 63.7% recall); 3/85 target-absent-query hits unchanged, no ordinary matches lost. | [Contrastive deep search](../CONTRAST_DEEP_SEARCH_BENCHMARK.md) |
| Does separate category review recognize additional exact everyday labels? | 148 audited photos, 102 references: **0 → 61** exact-label matches, 61/66 clear correct proposals, 0/65 verified full-scope negative hits. Seven categories met the stronger coverage criterion; broad-label matches are assessed separately. | [Extra-category benchmark](../EXPANDED_CATEGORIES_BENCHMARK.md) |
| Can a latest-frame slot reduce stale results? | Controlled 30 FPS/100 ms processing simulation: median result age **334.91 → 102.09 ms**. This measures the simulated queue, not physical webcam speed. | [Latest-frame benchmark](../LATEST_FRAME_BENCHMARK.md) |

Functional checks also verified that 255 Chinese names and all 10,710 explicit color/name forms have the intended English prompt behavior. Actual dashboard and recorded-video tests on equivalent Chinese/English queries produced identical results and normal scene counts/CSV. That is input parity, not a recognition-accuracy benchmark.

The more detailed reports retain the original model configurations, frozen manifests, source image IDs/hashes, evaluation scripts, exclusions and known limitations. Official raw images and pretrained weights are not redistributed. The historical [S versus L recheck](../HIGH_ACCURACY_BENCHMARK.md) and [four-class focused pilot](../BENCHMARK.md) remain available.

Run the automated software checks:

```bash
python -m unittest discover -s tests -v
```

The latest software release passed 68 automated tests of exact-name search, scene preservation, optional category review, caching and capture behavior, in addition to actual dashboard and recorded-video replay integration checks. Physical Mac-camera acceptance remains a separate step.

## Project layout

| File | Responsibility |
|---|---|
| `app.py` | Streamlit still-image dashboard |
| `webcam_live.py` | Live/recorded-video runtime, overlays and exports |
| `vision_runtime.py` | Common detector profiles, boxes, annotation and smoothing |
| `expanded_detection.py`, `expanded_profile.json` | Optional pinned two-model category review and its verified configuration |
| `target_search.py`, `target_translation.py` | Exact aliases, text prompts, conservative candidate fusion and bounded bilingual input |
| `latest_frame.py`, `snapshot_cache.py`, `live_metrics.py` | Camera freshness, current-image reuse and opt-in performance measurements |
| `tests/`, `benchmark_*.py`, `*_results/` | Software tests and reproducible evaluation evidence |

## Other detection modes

Everyday is the recommended general-purpose default. The COCO detector and earlier text-defined focused profiles remain available; the focused profiles restrict the vocabulary rather than retrain the model.

```bash
python webcam_live.py --mode coco
python webcam_open.py
python webcam_open.py --profile desk
python webcam_open.py --profile desk-precise
python webcam_open.py --objects "mobile phone,eyeglasses,hair comb,eraser" --confidence 0.25
python webcam_open.py --profile desk --image bus.jpg --output detection_result.jpg
```

The desk profiles focus on phone, book, coffee cup and eyeglasses; the precision-first version trades some recall for fewer unmatched predictions. For the original COCO still-image demo:

```bash
curl -L https://ultralytics.com/images/bus.jpg -o bus.jpg
python detect.py --source bus.jpg --conf 0.25
```

## Limitations and credit

This is a local research/portfolio application built on pretrained detector weights. The custom benchmarks assess a subset of object categories; several use incomplete source annotations, while the expanded-category report also includes a fully audited cohort within its ten-category scope. Unmatched boxes are a precision **proxy**, and not every such box is a confirmed false positive. Unknown overlap with original model pretraining data cannot be ruled out.

Small objects, occlusion, lighting, unusual objects, semantically similar objects and descriptive attributes remain difficult. In particular, this project has not established reliable comb, eraser, badminton shuttlecock or key recognition. An empty result means no candidate passed the check, not that the object is absent. The default 365-name vocabulary is not measured accuracy for all 365 categories.

Object detection is powered by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0. Evaluation uses original [Objects365](https://www.objects365.org/) source material under the dataset's applicable terms.
