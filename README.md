# AI Object Detection

An image-based object detection application built with Python, pretrained YOLO11n and Streamlit.

## Features
- Image upload and object detection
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

Upload a JPG or PNG image and adjust the confidence threshold.

## Command-line example

    curl -L https://ultralytics.com/images/bus.jpg -o bus.jpg
    python detect.py --source bus.jpg --conf 0.25

The YOLO11n weights are downloaded automatically if needed.

## Limitations
This project uses pretrained weights rather than a custom-trained model. Results depend on image quality, object visibility and the confidence threshold.

## Credits
Object detection is powered by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0.

## Live Webcam Detection

Run the original YOLO11n webcam detector:

    python webcam.py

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
