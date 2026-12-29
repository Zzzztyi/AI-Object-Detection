# AI Object Detection

A local computer-vision application for images and real-time video, built with Python, Ultralytics pretrained models, OpenCV and Streamlit. The default Everyday profile uses a benchmark-selected Objects365 model with a 365-category vocabulary; verified coverage is reported separately.

## Features
- Image upload and optional camera snapshots
- Live webcam and recorded-video recognition with labels, confidence scores, frame counts, and optional box smoothing
- Multiple selectable detector profiles, including a configurable open vocabulary
- Optional current-image target search combining broad scene matches with separate text-prompt candidates and an independent exact-label high-detail review
- Optional larger-model inspection of the current image or paused live frame, without slowing the normal detector
- Annotated image and video export
- Adjustable confidence threshold
- CSV export of counts and detection coordinates
- Command-line and web interfaces

## Installation

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run the web application

    python -m streamlit run app.py

Upload a JPG or PNG image, or take a still camera snapshot. Choose a detector profile and confidence threshold in the sidebar. The dashboard offers counts, detection coordinates, and annotated image downloads. Browser camera snapshots are not continuous live video. The web dashboard reuses only the current image’s detection results within that UI session when the model, threshold, device and image are unchanged; removing or changing the image clears/replaces the result. No image bytes or result history are stored by this cache. A real Streamlit integration check with the pretrained models reduced repeated native inference calls from four to one across the same image rerun, target search and larger-model recheck, with identical scene metrics/tables; this is an inference-call count, not a Mac speed measurement.

In Everyday mode, expand **Find an object in this image** to enter one target such as `mobile phone`, `eyeglasses`, or `手机`. The same target parser supports over 250 curated Simplified/Traditional Chinese everyday names and explicit color-plus-name phrases (e.g. `黑色梳子` → `black hair comb`). It shows the English model prompt in the dashboard, preserves adjective specificity, and rejects unsupported Chinese descriptions rather than silently guessing. Phrase results are unconfirmed model candidates, not reliable color verification; the vocabulary is an input convenience, not a claim of tested recognition for every name. The live `--find` option uses the same parser. Functional checks covered all 252 curated name entries and 10,584 explicit color/name forms, plus actual dashboard and six-frame video replay comparisons of Chinese and equivalent English prompts; outputs and broad counts/CSV were identical. Equivalent prompts reuse the same cached text detector. These are language-input parity checks, not new recognition-accuracy measurements. Scene matches retain the current full-image detections; the optional text-model pass proposes additional distinct candidates without changing the original counts. Install the CLIP dependency below for the extra pass. No match means no prediction passed the threshold, not proof that the item is absent. See [TARGET_SEARCH_BENCHMARK.md](TARGET_SEARCH_BENCHMARK.md) for tested results and limitations. The optional checkbox **Also recheck the exact object label with the larger model** shows separate X-model results at 0.45, preserving ordinary search and original downloads. An independent 212-photo test matched 78/164 audited references vs 63/164 for ordinary search, with 0/95 verified target-absent queries producing X matches; comb/eraser/key remained difficult. See [TARGET_DETAIL_BENCHMARK.md](TARGET_DETAIL_BENCHMARK.md). 

The additional opt-in **Search more deeply only if ordinary target search is empty** option compares selected exact everyday object names with visually related alternatives using a larger text model; a separate 217-photo evaluation improved reference matches 80→100/157, with no additional target-absent-query hits. See [CONTRAST_DEEP_SEARCH_BENCHMARK.md](CONTRAST_DEEP_SEARCH_BENCHMARK.md) for supported names, limitations and reproducibility. The live paused F check supports the same option via --deep-search together with --find. This is not attribute verification or Mac webcam accuracy.

For a slower optional independent check in Everyday mode, expand **Higher-accuracy image recheck** and click **Recheck with larger model**. The original results and downloads are unchanged. The benchmark-selected optional recheck now uses the larger YOLO26x Objects365 model (fixed 0.45 threshold), not the fast default. On a separate 233-photo test it matched 357/452 audited references versus 339/452 for the previous YOLO26l mode. See [NATIVE_X_BENCHMARK.md](NATIVE_X_BENCHMARK.md) for the comparison, remaining limitations and reproducibility; the [prior larger-model benchmark](HIGH_ACCURACY_BENCHMARK.md) remains available.

## Legacy command-line example (COCO)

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

To highlight a requested object in the current live scene while keeping all broad detections and exports:

    python webcam_live.py --find "手机"

Press **P** to pause the current frame, then **F** for a single optional text-prompt check in a separate window. The text candidates are unconfirmed and never enter the broad scene CSV; resume to close the check window. The normal live loop uses only the broad model.

To enable the optional contrastive fallback for a supported exact object name:

    python webcam_live.py --find "计算器" --deep-search

The paused F check uses the deeper text model only if its ordinary search is empty. The first deep check may download the official larger text model (about 164 MiB). This does not affect normal live inference or exports.

In Everyday mode, press **P** then **D** for the optional larger-model recheck, whether or not you entered a target. It runs on the same paused image and opens separate predictions at its fixed 0.45 threshold. The default live model and CSV are unchanged; press P again to close the review and resume. The first use may download the larger YOLO26x model (approximately 115 MiB).

Controls: Q quits, + / - adjust confidence, P pauses, D checks a paused Everyday image, S saves a snapshot, T toggles optional smoothing. The overlay shows rolling inference processing throughput (not the camera frame rate) and current visible object counts. Smoothing matches only same-label, high-overlap boxes and never retains detections that are missing from the current frame.

For a live camera where processing is slower than the capture rate, optionally prefer fresh frames instead of processing a backlog:

    python webcam_live.py --latest-frame

This uses one latest-only frame slot and may skip frames. The overlay reports capture-read-completion to inference-result latency and skipped delivered frames (not sensor-to-screen latency or the camera FPS). P freezes the displayed image while the camera continues to refresh the local slot; no frames are saved unless requested. CSV frame numbers still count analyzed frames. This mode is camera-only, does not support constant-rate MP4 export, and leaves the standard recorded-video path unchanged. See [LATEST_FRAME_BENCHMARK.md](LATEST_FRAME_BENCHMARK.md) for the controlled simulation and replay checks. Real Mac camera latency is not yet measured.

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

Everyday remains the recommended general-purpose default. The following older, focused open-vocabulary modes remain available for specific scenes. For a focused four-category mode covering phone, book, coffee cup and eyeglasses:

    python webcam_open.py --profile desk

For a precision-first version of the same four categories (fewer false positives, but more missed detections, including eyeglasses):

    python webcam_open.py --profile desk-precise

For explicit custom classes:

    python webcam_open.py --objects "mobile phone,eyeglasses,hair comb,eraser" --confidence 0.25

For a headless still-image test:

    python webcam_open.py --profile desk --image bus.jpg --output detection_result.jpg

The focused modes restrict the vocabulary; they do not retrain the model.
See [BENCHMARK.md](BENCHMARK.md) for the earlier focused benchmark and its limitations.

## Broader everyday-object evaluation

See [EVERYDAY_BENCHMARK.md](EVERYDAY_BENCHMARK.md) for the 258-photo, 31-category audited pilot, frozen model selection, independent holdout results, and limitations. The previous focused benchmark remains available in [BENCHMARK.md](BENCHMARK.md). Unreleased experiments are not part of the application.
