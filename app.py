"""Interactive local image recognition dashboard. Live video: webcam_live.py."""
import threading
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image,ImageOps
from vision_runtime import MODES,settings,Detector,annotate,object_counts

st.set_page_config(page_title="AI Vision | Object Detection",page_icon="🔍",layout="wide")
@st.cache_resource
def load_model(mode,objects,device):
    return Detector(settings(mode,objects),device),threading.Lock()

st.title("AI Vision")
st.caption("Everyday object detection • Local inference • Multiple recognition modes")
st.sidebar.header("Recognition settings")
mode=st.sidebar.selectbox("Model / vocabulary",list(MODES),format_func=MODES.get)
custom=None
if mode=='broad':
    if st.sidebar.checkbox("Use custom object names"):
        custom=st.sidebar.text_area("Comma-separated names","person, bottle, book, mobile phone, eyeglasses")
try:profile=settings(mode,custom)
except ValueError as exc:
    st.error(str(exc));st.stop()
confidence=st.sidebar.slider("Confidence threshold",.05,.95,float(profile.confidence),.05,key=f"confidence_{mode}")
device=st.sidebar.selectbox("Compute device",["Auto","CPU","Apple MPS"])
device_arg={"Auto":None,"CPU":"cpu","Apple MPS":"mps"}[device]
if mode=='everyday':
    st.sidebar.info('The selected 365-class pretrained model improved on the audited everyday pilot. Recognition is not guaranteed for all 365 classes.')
if mode=='desk-precise':
    st.sidebar.info("Fewer false positives in our focused benchmark, but more missed objects.")
if mode=='desk':
    st.sidebar.info("Focused benchmark mode: phone, book, coffee cup and eyeglasses.")
if profile.names:st.sidebar.caption(f"{len(profile.names)} active text-defined categories")

image_tab,help_tab=st.tabs(["Image / camera snapshot","Live webcam"])
with help_tab:
    st.subheader("Real-time detection")
    st.markdown("Launch the live desktop detector to see moving boxes, current object counts, confidence scores, and processing speed.")
    command=f"python webcam_live.py --mode {mode} --confidence {confidence:.2f}"
    if device_arg:command+=f" --device {device_arg}"
    if custom:
        import shlex
        command+=" --objects "+shlex.quote(custom)
    st.code(command,language="bash")
    st.markdown("**Controls:** Q quit, + / - threshold, P pause, S save frame, T smoothing.")
    st.caption("The browser's camera control is for still snapshots. The desktop live detector reads video continuously.")

with image_tab:
    source=st.radio("Image source",["Upload an image","Camera snapshot"],horizontal=True)
    uploaded=st.file_uploader("Upload a JPG or PNG",type=["jpg","jpeg","png"]) if source=="Upload an image" else st.camera_input("Take a photo")
    if uploaded is None:
        st.info("Add an image to run detection. Images are processed by the selected model on this computer.")
    else:
        try:
            with Image.open(uploaded) as original:
                rgb=np.array(ImageOps.exif_transpose(original).convert("RGB"))
        except (OSError,ValueError,Image.DecompressionBombError):
            st.error("Could not decode this image.");st.stop()
        frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        try:
            with st.spinner("Running object detection…"):
                model,lock=load_model(mode,custom,device_arg)
                with lock:detections=model.detect(frame,confidence)
        except Exception as exc:
            st.error(f"Detection could not run: {exc}")
            st.info("Check model weights and selected device. For open vocabulary, the additional Ultralytics CLIP package is required.")
            st.stop()
        annotated=annotate(frame,detections)
        counts=object_counts(detections)
        left,right=st.columns(2)
        left.image(rgb,caption="Original image",width="stretch")
        right.image(annotated,channels="BGR",caption="Detected objects",width="stretch")
        m1,m2,m3=st.columns(3)
        m1.metric("Objects detected",len(detections))
        m2.metric("Unique classes",len(counts))
        m3.metric("Threshold",f"{confidence:.0%}")
        if not detections:st.warning("No objects passed the selected threshold.")
        summary=pd.DataFrame(sorted(counts.items(),key=lambda x:(-x[1],x[0])),columns=["Object","Count"])
        details=pd.DataFrame([[d.label,round(d.confidence,3),*d.box] for d in detections],columns=["Object","Confidence","x1","y1","x2","y2"])
        a,b=st.columns(2)
        with a:
            st.subheader("Object counts");st.dataframe(summary,hide_index=True)
            if not summary.empty:st.bar_chart(summary,x="Object",y="Count")
            st.download_button("Download counts CSV",data=summary.to_csv(index=False),file_name="counts.csv",mime="text/csv")
        with b:
            st.subheader("Detection details");st.dataframe(details,hide_index=True)
            st.download_button("Download detections CSV",data=details.to_csv(index=False),file_name="detections.csv",mime="text/csv")
        ok,encoded=cv2.imencode(".png",annotated)
        if ok:st.download_button("Download annotated image",data=encoded.tobytes(),file_name="annotated.png",mime="image/png")
        st.caption("Confidence is a model score, not a guarantee of correctness. Detection can miss objects or misclassify similar items.")
