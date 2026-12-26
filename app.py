import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="AI Object Detection", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

st.title("AI Object Detection")
st.caption("Powered by YOLO11n | Python & Streamlit")

confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.05)
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")

    model = load_model()
    result = model.predict(source=image, conf=confidence, verbose=False)[0]

    left, right = st.columns(2)
    left.image(image, caption="Original image")
    right.image(result.plot(), channels="BGR", caption="Detection result")

    counts = {}
    detections = []

    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        score = box.conf.item()
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        counts[label] = counts.get(label, 0) + 1
        detections.append([label, round(score, 3), x1, y1, x2, y2])

    summary = pd.DataFrame(list(counts.items()), columns=["Object", "Count"])
    details = pd.DataFrame(detections, columns=["Object", "Confidence", "x1", "y1", "x2", "y2"])

    st.subheader("Detection Summary")
    st.metric("Total objects", len(result.boxes))
    st.dataframe(summary, hide_index=True)

    st.download_button(
        "Download Summary CSV",
        data=summary.to_csv(index=False),
        file_name="counts.csv",
        mime="text/csv"
    )

    st.subheader("Detection Details")
    st.dataframe(details, hide_index=True)

    st.download_button(
        "Download Details CSV",
        data=details.to_csv(index=False),
        file_name="detections.csv",
        mime="text/csv"
    )