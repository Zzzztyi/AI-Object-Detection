# AI Object Detection

**Real-time object detection, bilingual object search, and on-demand high-detail inspection.**

A local computer-vision application for webcams, images, and recorded video. Instead of running the largest model on every frame, it uses a fast pretrained YOLO detector for continuous detection and optional independent checks for difficult objects. No camera image is uploaded by this application; models run locally after their weights have been downloaded.

**Python · YOLO / YOLOE · OpenCV · Streamlit · Apple Silicon (MPS)**

## What it does

| Feature | Experience |
| --- | --- |
| **Live detection** | View bounding boxes, object names, confidence scores, and counts in the webcam window. |
| **Image dashboard** | Upload an image or take a still camera snapshot, adjust confidence, inspect detections, and download results. |
| **High-detail inspection** | Pause the current frame and independently recheck it with a larger model; ordinary scene detections remain unchanged. |
| **Text-directed search** | Search the current view in English or 255 curated Simplified/Traditional Chinese object names. |
| **Additional category review** | Opt in to a separate two-model inspection for ten specific everyday-object labels. |
| **Responsive capture and export** | Prefer the newest available camera frame when needed, or process every frame of a recorded video and export annotated MP4/CSV. |

The default YOLO26s Objects365 model has a 365-name pretrained vocabulary. That is not a guarantee of recognition accuracy for all 365 categories.

## Engineering results

| Evaluation | Result |
| --- | --- |
| Everyday-object recognition | **233 → 315** matched reference boxes (43.6% → 59.0% recall), on 131 independently held-out images and 534 assessed boxes. |
| Latest-frame capture | **334.91 → 102.09 ms** median result age in a controlled capture-queue simulation. |
| Software quality | **68 automated tests** passed for the V1 software release, including search, category review, caching, and capture behavior. |

![Held-out comparison of YOLO11n, YOLOE, and the selected Everyday detector](everyday_results/holdout_comparison.svg)

*The chart is from the actual [Everyday model-selection benchmark](EVERYDAY_BENCHMARK.md). Matches use one-to-one same-label boxes at IoU ≥ 0.50 within the assessed categories. Incomplete source annotations mean unmatched predictions are a precision proxy, not confirmed false positives. These are not official mAP scores. Queue results are simulated, not physical Mac camera FPS or sensor-to-screen latency.*

## Quick start

Clone, create a virtual environment, and install the pinned dependencies:

```bash
git clone https://github.com/Zzzztyi/AI-Object-Detection.git
cd AI-Object-Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Live webcam**

```bash
python webcam_live.py
```

On Apple Silicon, use the optional MPS device:

```bash
python webcam_live.py --device mps
```

Press **P** to pause, **D** to run the independent larger-model review, and **Q** to quit. The first inference may download official pretrained weights. Grant camera access when your operating system requests it. Use `--device cpu` if MPS is unavailable.

**Local image dashboard**

```bash
python -m streamlit run app.py
```

The browser dashboard uses uploaded images and still camera snapshots, while `webcam_live.py` is the continuously running video interface.

Already installed? Close the app, run `git pull --ff-only` in your existing checkout, and activate the same virtual environment. [Full usage guide](docs/USAGE.md) covers text search, optional extra-category models, capture freshness, exports, and the Mac performance benchmark.

## How the system works

```mermaid
flowchart LR
    A[Webcam / image / video] --> B[Fast Everyday detector]
    B --> C[Scene boxes and counts]
    C --> D[Display / export]
    A --> E[Current or paused frame]
    E --> F[Optional larger model]
    E --> G[Optional text search]
    E --> H[Optional category review]
    F --> I[Separate review results]
    G --> I
    H --> I
```

The normal loop remains fast; expensive review branches are triggered only on request and never overwrite the original scene results. A latest-only capture slot reduces processing backlog, while standard recorded-video export preserves every frame. Same-image caching avoids unnecessary repeated inference.

## Project evidence and documentation

- [User guide and full evaluation summary](docs/USAGE.md)
- [Everyday detector selection](EVERYDAY_BENCHMARK.md) — frozen independent comparison with the original model.
- [Larger-model inspection](NATIVE_X_BENCHMARK.md) — separate high-detail results.
- [Text-directed search](TARGET_SEARCH_BENCHMARK.md) and [contrastive deep search](CONTRAST_DEEP_SEARCH_BENCHMARK.md) — recovery of missed targets without replacing broad detections.
- [Additional category review](EXPANDED_CATEGORIES_BENCHMARK.md) — two-model current-frame review, independent evidence and failed/limited cases.
- [Latest-frame benchmark](LATEST_FRAME_BENCHMARK.md) — controlled queue simulation and its limitations.

The detailed reports retain configurations, audited holdout manifests, image IDs and hashes, evaluation scripts, exclusions, and reproducibility instructions. They also document earlier experiments, including unsuccessful approaches.

Run the software tests:

```bash
python -m unittest discover -s tests -v
```

For the file-by-file architecture and optional model installation, see the [full guide](docs/USAGE.md#project-layout).

## Scope and limitations

This is a research and portfolio application built around **pretrained** models. The engineering contribution is model evaluation and selection, the inference workflow, bilingual target search, caching, capture scheduling, and independent testing. It does not claim to train a new foundation model.

Performance varies with hardware, lighting, occlusion, object size, and model vocabulary. Physical Mac-camera speed has not been measured by the cloud experiments. Reliable recognition of combs, erasers, badminton shuttlecocks, and keys is not established. An empty search result does not prove that an object is absent. Optional category review runs on CPU and is intentionally not placed in the live inference loop.

## License and credits

[AGPL-3.0](LICENSE). The detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and associated official pretrained models. Evaluation uses source material from [Objects365](https://www.objects365.org/) and other sources identified in the reports, subject to their original terms. Original photos and pretrained weights are not redistributed in this repository.
