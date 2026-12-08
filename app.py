"""Streamlit app: forest fire detection on images and video frames."""
import json
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

MODEL_PATH = os.getenv("MODEL_PATH", "models/fire_model.keras")
THRESH_PATH = os.getenv("THRESHOLD_PATH", "models/threshold.json")
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Forest Fire Detection", page_icon="🔥")


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


def default_threshold():
    try:
        with open(THRESH_PATH) as f:
            return float(json.load(f)["threshold"])
    except Exception:
        return 0.3


def prob_fire(model, rgb_images):
    batch = np.stack(
        [cv2.resize(im, IMG_SIZE, interpolation=cv2.INTER_AREA) for im in rgb_images]
    ).astype("float32")
    return model.predict(batch, verbose=0).ravel()


st.title("🔥 Forest Fire Detection")
st.caption("MobileNetV2 transfer-learning classifier. Threshold favours recall.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model at `{MODEL_PATH}`: {e}")
    st.stop()

threshold = st.sidebar.slider("Decision threshold", 0.01, 0.99, default_threshold(), 0.01)
st.sidebar.write("Lower = more sensitive (fewer missed fires, more false alarms).")
mode = st.radio("Input type", ["Image", "Video"], horizontal=True)

if mode == "Image":
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if f:
        img = np.array(Image.open(f).convert("RGB"))
        p = float(prob_fire(model, [img])[0])
        st.image(img)
        st.metric("Fire probability", f"{p:.1%}")
        if p >= threshold:
            st.error("🔥 FIRE DETECTED")
        else:
            st.success("No fire detected")

else:
    f = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    every_n = st.slider("Analyse every N-th frame", 1, 60, 15)
    if f and st.button("Analyse video"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(f.read())
            path = tmp.name

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        results, idx = [], 0
        bar = st.progress(0.0)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every_n == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results.append((idx, float(prob_fire(model, [rgb])[0]), rgb))
            idx += 1
            bar.progress(min(idx / total, 1.0))
        cap.release()
        os.remove(path)

        if not results:
            st.warning("No frames could be read from this video.")
        else:
            probs = [r[1] for r in results]
            flagged = [r for r in results if r[1] >= threshold]
            st.metric("Frames analysed", len(results))
            st.metric("Frames flagged as fire", len(flagged))
            if flagged:
                first = flagged[0]
                st.error(f"🔥 FIRE DETECTED, first at ~{first[0] / fps:.1f}s (frame {first[0]})")
                st.image(first[2], caption=f"First flagged frame, P(fire)={first[1]:.1%}")
            else:
                st.success("No fire detected in sampled frames")
            st.line_chart({"P(fire)": probs})
