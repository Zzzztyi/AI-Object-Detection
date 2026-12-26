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
