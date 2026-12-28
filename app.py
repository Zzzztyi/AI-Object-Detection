"""Interactive local image recognition dashboard. Live video: webcam_live.py."""
import threading
from time import perf_counter
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image,ImageOps
from vision_runtime import MODES,settings,Detector,annotate,object_counts,high_accuracy_settings
from target_search import parse_query,scene_targets,prompt_settings,add_text_candidates,display_targets
from snapshot_cache import SnapshotCache,snapshot_key

st.set_page_config(page_title="AI Vision | Object Detection",page_icon="🔍",layout="wide")
@st.cache_resource
def load_model(mode,objects,device):
    return Detector(settings(mode,objects),device),threading.Lock()

@st.cache_resource(max_entries=2)
def load_high_accuracy(device):
    return Detector(high_accuracy_settings(),device),threading.Lock()

@st.cache_resource(max_entries=2)
def load_target(query,device):
    return Detector(prompt_settings(query),device),threading.Lock()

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
    st.caption("For a live camera only, append --latest-frame to prefer the newest frame when inference falls behind. This may skip frames; standard recorded-video mode is unchanged.")
    if mode=="everyday":
        st.caption('Press P to pause, then D for an optional more accurate full-frame recheck. Press P again to resume the fast detector.')
        st.caption('Optional live target highlighting: append --find "手机". Press P to pause, then F for the separate text-prompt check.')

with image_tab:
    source=st.radio("Image source",["Upload an image","Camera snapshot"],horizontal=True)
    uploaded=st.file_uploader("Upload a JPG or PNG",type=["jpg","jpeg","png"]) if source=="Upload an image" else st.camera_input("Take a photo")
    if uploaded is None:
        st.session_state.pop("_current_scene_cache",None)
        st.info("Add an image to run detection. Images are processed by the selected model on this computer.")
    else:
        try:
            with Image.open(uploaded) as original:
                rgb=np.array(ImageOps.exif_transpose(original).convert("RGB"))
        except (OSError,ValueError,Image.DecompressionBombError):
            st.session_state.pop("_current_scene_cache",None)
            st.error("Could not decode this image.");st.stop()
        frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        try:
            with st.spinner("Running object detection…"):
                model,lock=load_model(mode,custom,device_arg)
                if "_current_scene_cache" not in st.session_state:
                    st.session_state["_current_scene_cache"]=SnapshotCache()
                cache=st.session_state["_current_scene_cache"]
                key=snapshot_key(uploaded.getvalue(),source,profile,confidence,device_arg,model)
                def infer_current():
                    with lock:return model.detect(frame,confidence)
                detections=cache.detect(key,infer_current)
        except Exception as exc:
            st.session_state.pop("_current_scene_cache",None)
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

        if mode=="everyday":
            with st.expander("Higher-accuracy image recheck (optional)"):
                st.caption("Run the benchmark-selected larger model on this same image at its fixed 45% threshold. It is slower and can also miss or mislabel objects. Original results and downloads remain unchanged.")
                if st.button("Recheck with larger model",key="high_accuracy_check"):
                    start=perf_counter()
                    try:
                        with st.spinner("Running the larger model…"):
                            other,other_lock=load_high_accuracy(device_arg)
                            with other_lock:review=other.detect(frame)
                        st.image(annotate(frame,review),channels="BGR",caption="Larger model · separate results",width="stretch")
                        st.dataframe(pd.DataFrame([[d.label,round(d.confidence,3),*d.box] for d in review],columns=["Object","Confidence","x1","y1","x2","y2"]),hide_index=True)
                        st.caption(f"Larger model: {len(review)} detections, {perf_counter()-start:.2f} s including any initialization. These are independent predictions, not confirmed corrections.")
                        if not review:st.info("No objects passed the larger model threshold; objects may still be present.")
                    except Exception as exc:
                        st.warning(f"The optional larger-model recheck could not run: {exc}. Original results remain available.")
            with st.expander("Find an object in this image (optional)"):
                st.markdown("Search the current view without replacing the full scene. Enter an object name or short English phrase. Common Chinese names such as 手机 and 眼镜 also work.")
                with st.form("target_search_form"):
                    target_input=st.text_input("Object to find",placeholder="mobile phone, eyeglasses, hair comb… (one at a time)")
                    extra=st.checkbox("Also check with a text-prompt detector",value=True,help="One extra model pass. Text candidates may be incorrect; the full scene counts remain unchanged.")
                    submitted=st.form_submit_button("Find in current image")
                if submitted:
                    try:
                        q=parse_query(target_input)
                        evidence=scene_targets(detections,q)
                        if extra:
                            start=perf_counter()
                            try:
                                with st.spinner("Checking the requested target…"):
                                    other,other_lock=load_target(q,device_arg)
                                    with other_lock:additional=other.detect(frame)
                                evidence=add_text_candidates(evidence,additional,q)
                                st.caption(f"Text-model check: {perf_counter()-start:.2f} s including any model initialization. Candidate confidence is not a correctness probability.")
                            except Exception as exc:
                                st.warning(f"The optional text-model check could not run: {exc}. The broad scene results are still available.")
                        if evidence:
                            st.image(annotate(frame,display_targets(evidence)),channels="BGR",caption=f"Target search: {q.prompt}",width="stretch")
                            st.dataframe(pd.DataFrame([{"Object":e.detection.label,"Evidence":e.source,"Model score":round(e.detection.confidence,3)} for e in evidence]),hide_index=True)
                        else:
                            st.info("No target passed the search threshold in this image. The object may still be present.")
                        st.caption("Scene matches and additional text candidates are displayed separately; the original scene counts and downloads are unchanged. Custom phrases may be missed or misclassified.")
                    except ValueError as exc:st.error(str(exc))
                    except Exception as exc:st.error(f"Target search could not run: {exc}")
