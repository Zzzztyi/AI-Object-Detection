# AI Object Detection

A local computer-vision application for images and real-time video, built with Python, Ultralytics pretrained models, OpenCV and Streamlit. The default Everyday profile uses a benchmark-selected Objects365 model with a 365-category vocabulary; verified coverage is reported separately.

## Features
- Image upload and optional camera snapshots
- Live webcam and recorded-video recognition with labels, confidence scores, frame counts, and optional box smoothing
- Multiple selectable detector profiles, including a configurable open vocabulary
- Annotated image and video export
- Adjustable confidence threshold
- Bounding box visualization
- Object counting and confidence scores
- CSV export of counts and detection coordinates
- Command-line and web interfaces

## Installation

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run the web application

    python -m streamlit run app.py

Upload a JPG or PNG image, or take a still camera snapshot. Choose a detector profile and confidence threshold in the sidebar. The dashboard offers counts, detection coordinates, and annotated image downloads. Browser camera snapshots are not continuous live video.

## Command-line example

    curl -L https://ultralytics.com/images/bus.jpg -o bus.jpg
    python detect.py --source bus.jpg --conf 0.25

The YOLO11n weights are downloaded automatically if needed.

## Limitations
The released Everyday, COCO and open-vocabulary modes use pretrained weights. An independently evaluated 31-category curated pilot supports the Everyday selection; it does not prove all 365 classes work equally well. Recognition can miss objects or misclassify visually similar items. Confidence scores are not calibrated correctness probabilities. Physical macOS camera speed has not been verified in the cloud.

## Credits
Object detection is powered by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0.

## Live Webcam Detection

Launch the upgraded live desktop detector (default: Everyday):

    python webcam_live.py

Controls: Q quits, + / - adjust confidence, P pauses, S saves a snapshot, T toggles optional smoothing. The overlay shows instantaneous rolling inference-plus-pipeline processing speed and current visible object counts. Smoothing matches only same-label, high-overlap boxes and never retains detections that are missing from the current frame.

For the original COCO model, run:

    python webcam_live.py --mode coco

For reproducible recorded-video testing and export, without opening a camera window:

    python webcam_live.py --source input.mp4 --headless --output annotated.mp4 --csv detections.csv

The original webcam.py remains available. To request the Apple GPU, pass --device mps; if that backend is unsupported, use --device cpu. The first run may download the official pretrained model.

## Open-Vocabulary Detection

Install the additional text encoder dependency:

    pip install https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip

Run YOLOE with customizable object categories:

    python webcam_open.py

Use + or - to adjust the confidence threshold, and Q to exit.

The open-vocabulary model supports text-defined categories beyond the original COCO vocabulary. Recognition can still produce false positives and missed detections.

## Evaluated detection modes

The original broad vocabulary remains available. For a focused four-category mode covering phone, book, coffee cup and eyeglasses:

    python webcam_open.py --profile desk

For a precision-first version of the same four categories (fewer false positives, but more missed detections, including eyeglasses):

    python webcam_open.py --profile desk-precise

For explicit custom classes:

    python webcam_open.py --objects "mobile phone,eyeglasses,hair comb,eraser" --confidence 0.25

For a headless still-image test:

    python webcam_open.py --profile desk --image bus.jpg --output detection_result.jpg

The focused modes restrict the vocabulary; they do not retrain the model.
See [BENCHMARK.md](BENCHMARK.md) for the reproducible dataset manifest, audit decisions, calibration and independent holdout metrics.

## Experimental two-class transfer learning (v4)

This project now contains a completed YOLO11n transfer-learning experiment on a curated subset of official Objects365 v2, with train-only crops and separate validation and test patches. See [STATIONERY_EXPERIMENT.md](STATIONERY_EXPERIMENT.md) for the training history, methodology, quantitative test results, and limitations.

**The specialist is experimental and did not outperform the threshold-selected broad YOLOE baseline on independent-test F1. Keep the v3 general detector as the recommended default.**

To try the experimental trained checkpoint:

    python webcam_stationery.py

For an optional heuristic broad YOLOE overlay:

    python webcam_stationery.py --hybrid

For a headless still-image test:

    python webcam_stationery.py --image bus.jpg --output stationery_result.jpg

The 0.10 default specialist confidence was set on validation only. Both modes are prototypes, not a validated production fix for comb or eraser.

## Broader everyday-object evaluation

See [EVERYDAY_BENCHMARK.md](EVERYDAY_BENCHMARK.md) for the 258-photo, 31-category audited pilot, frozen model selection, independent holdout results, and limitations. The previous four-object benchmark remains in BENCHMARK.md.
