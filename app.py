"""Road Damage Detection and Automated Condition Assessment: Streamlit app.

Run locally:  streamlit run app.py
Put your trained weights at models/best.pt (from the Colab notebook).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.severity import READABLE, assess, write_report

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "models" / "best.pt"
RESULTS = ROOT / "results"

# Colours per damage type (BGR for OpenCV)
COLOURS = {"D00": (255, 170, 0), "D10": (0, 200, 255), "D20": (180, 80, 255), "D40": (60, 60, 255)}

st.set_page_config(page_title="Road Damage Detection · Bangladesh", page_icon="🛣️", layout="wide")


@st.cache_resource
def load_model():
    from ultralytics import YOLO
    if not WEIGHTS.exists():
        return None
    return YOLO(str(WEIGHTS))


def detect(model, image: np.ndarray, conf: float):
    res = model.predict(image, conf=conf, verbose=False)[0]
    out = []
    for b in res.boxes:
        cls = model.names[int(b.cls)]
        out.append((cls, float(b.conf), tuple(float(v) for v in b.xyxy[0].tolist())))
    return out


def draw(image: np.ndarray, assessment) -> np.ndarray:
    img = image.copy()
    thick = max(2, img.shape[1] // 400)
    for d in assessment.defects:
        x1, y1, x2, y2 = map(int, d.box)
        c = COLOURS.get(d.cls, (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, thick)
        label = f"{d.name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


st.title("Road Damage Detection & Automated Condition Assessment")
st.caption("YOLOv8 trained on RDD2022 (India) and tested on roads in Bangladesh · by Sabah Azrin Karim")

if "history" not in st.session_state:
    st.session_state.history = []

tab_detect, tab_analytics, tab_models, tab_about = st.tabs(
    ["Detect", "Analytics", "Model comparison", "About"])

with tab_detect:
    model = load_model()
    if model is None:
        st.warning("No trained model found. Add your weights at `models/best.pt`.")
    left, right = st.columns([1, 2])
    with left:
        upload = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"])
        road = st.text_input("Road (optional)", placeholder="Mirpur Road")
        city = st.text_input("City (optional)", placeholder="Dhaka")
        conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    if upload and model is not None:
        rgb = np.array(Image.open(upload).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        a = assess(detect(model, bgr, conf), rgb.shape[1], rgb.shape[0], min_conf=conf)
        with right:
            st.image(cv2.cvtColor(draw(bgr, a), cv2.COLOR_BGR2RGB), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Defects", len(a.defects))
        m2.metric("Severity score", f"{a.total_score:g}")
        m3.metric("Condition", a.condition)
        st.subheader("Road condition report")
        st.text(write_report(a, road, city))
        if a.defects:
            st.dataframe(pd.DataFrame([{
                "Type": d.name, "Confidence": round(d.confidence, 2),
                "Area (% of image)": d.area_pct, "Size": d.size, "Score": d.score,
            } for d in a.defects]), hide_index=True, use_container_width=True)
        key = (upload.name, conf)
        if key not in {h["key"] for h in st.session_state.history}:
            st.session_state.history.append({"key": key, "image": upload.name, "road": road,
                                             "condition": a.condition, "score": a.total_score,
                                             "counts": a.counts()})

with tab_analytics:
    hist = st.session_state.history
    if not hist:
        st.info("Analyse a few photos in the Detect tab to see totals here.")
    else:
        counts = pd.Series(dtype=float)
        for h in hist:
            counts = counts.add(pd.Series(h["counts"], dtype=float), fill_value=0)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Defects by type, all photos**")
            st.bar_chart(counts.rename("count"))
        with c2:
            st.markdown("**Photos by condition**")
            order = ["Good", "Fair", "Poor", "Severe"]
            cond = pd.Series([h["condition"] for h in hist]).value_counts().reindex(order, fill_value=0)
            st.bar_chart(cond.rename("photos"))
        st.dataframe(pd.DataFrame([{k: v for k, v in h.items() if k not in ("key", "counts")}
                                   for h in hist]), hide_index=True, use_container_width=True)

with tab_models:
    table = RESULTS / "model_comparison.csv"
    if table.exists():
        df = pd.read_csv(table)
        st.dataframe(df, hide_index=True, use_container_width=True)
        for img in ("map_comparison.png", "per_class_ap.png", "india_vs_bangladesh.png"):
            if (RESULTS / img).exists():
                st.image(str(RESULTS / img))
    else:
        st.info("Run the Colab notebook to create results/model_comparison.csv.")

with tab_about:
    st.markdown(f"""
**What it does.** Finds four types of road damage in a photo, scores how serious they are and writes a
short condition report.

**Damage types (RDD2022):** {", ".join(f"{k} {v}" for k, v in READABLE.items())}.

**How severity works.** Each defect scores *type weight × size factor*. Potholes weigh 3, alligator
cracks 2, other cracks 1. Size is the box's share of the image: up to 1% small (×1), up to 5% medium
(×2), larger (×3). The total gives the condition: 0 Good, up to 3 Fair, up to 8 Poor, above 8 Severe.
These thresholds are project choices, not an engineering standard.

**Why Bangladesh.** The models were trained on Indian roads and tested on photos of Bangladeshi roads,
to measure how well a model trained in one country works in another.
""")
