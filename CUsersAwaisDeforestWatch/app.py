import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import json
import time
from datetime import datetime

st.set_page_config(
    page_title="DeforestWatch",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── History file (persists even after closing the app) ─────────────────────────
HISTORY_FILE = "detection_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history_entry(entry):
    history = load_history()
    history.insert(0, entry)   # newest first
    history = history[:200]    # keep last 200 entries
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f)

def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;700&display=swap');

html, body { background: #f8fafc !important; }
[class*="css"], .main, .block-container {
    background: #f8fafc !important;
    color: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
}
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    max-width: 1200px !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] > div {
    background: #ffffff !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #475569 !important;
    background: transparent !important;
}
section[data-testid="stSidebar"] input {
    background: #f1f5f9 !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 6px !important;
}

.sb-header {
    background: linear-gradient(160deg, #14532d 0%, #166534 60%, #15803d 100%);
    padding: 1.8rem 1.4rem 1.4rem;
    margin: -1rem -1rem 1.2rem -1rem;
    position: relative;
    overflow: hidden;
}
.sb-header::before {
    content: '🌳';
    position: absolute;
    right: -10px; top: -10px;
    font-size: 80px;
    opacity: 0.08;
    transform: rotate(-15deg);
}
.sb-header::after {
    content: '🌿';
    position: absolute;
    right: 20px; bottom: -5px;
    font-size: 50px;
    opacity: 0.1;
    transform: rotate(10deg);
}
.sb-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.2rem 0;
    letter-spacing: -0.02em;
}
.sb-logo em { color: #86efac; font-style: normal; }
.sb-sub {
    font-size: 0.7rem;
    color: #bbf7d0;
    letter-spacing: 0.05em;
    margin: 0;
}
.sb-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 2px 8px;
    font-size: 0.62rem;
    color: #dcfce7;
    margin-top: 0.7rem;
    font-weight: 500;
}

.sb-stats { display: flex; gap: 8px; margin: 0 0 1rem 0; padding: 0 0.2rem; }
.sb-stat {
    flex: 1;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 8px;
    padding: 0.6rem 0.5rem;
    text-align: center;
}
.sb-stat-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #15803d;
    line-height: 1;
}
.sb-stat-lbl {
    font-size: 0.58rem;
    color: #4ade80;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 2px;
}

.sb-section {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #94a3b8;
    margin: 1rem 0 0.5rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #f1f5f9;
}

.sb-tip {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 1px solid #bbf7d0;
    border-left: 3px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 0.8rem;
    font-size: 0.72rem;
    color: #15803d;
    margin: 0.8rem 0;
    line-height: 1.5;
}

.sb-footer {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin-top: 1rem;
    text-align: center;
}
.sb-footer-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    color: #16a34a;
}
.sb-footer-sub {
    font-size: 0.65rem;
    color: #94a3b8;
    line-height: 1.6;
    margin-top: 0.3rem;
}

.ftags { display: flex; flex-wrap: wrap; gap: 4px; margin: 0.4rem 0 0.6rem; }
.ftag {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 0.62rem;
    color: #64748b;
    font-family: monospace;
}

#MainMenu, footer { visibility: hidden !important; }
header { background: transparent !important; }
div[data-testid="stDecoration"] { display: none !important; }

.hero {
    background: linear-gradient(135deg, #14532d 0%, #166534 50%, #15803d 100%);
    border-radius: 16px;
    padding: 2.5rem 2.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '🌲';
    position: absolute;
    right: 30px; top: -10px;
    font-size: 120px;
    opacity: 0.07;
}
.hero::after {
    content: '🛰️';
    position: absolute;
    right: 160px; top: 20px;
    font-size: 60px;
    opacity: 0.08;
}
.hero-tag {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #86efac;
    margin-bottom: 0.5rem;
}
.hero h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.4rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    margin: 0 0 0.4rem 0 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.15 !important;
}
.hero h1 em { color: #86efac; font-style: normal; }
.hero p {
    font-size: 0.88rem !important;
    color: #dcfce7 !important;
    margin: 0 !important;
    line-height: 1.6 !important;
    max-width: 500px !important;
}
.hero-pills { display: flex; gap: 8px; margin-top: 1rem; flex-wrap: wrap; }
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.68rem;
    color: #ffffff;
    font-weight: 500;
}

.panel {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.panel-title {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #94a3b8;
    padding-bottom: 0.7rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid #f1f5f9;
}

.stats { display: flex; gap: 0.7rem; margin-top: 0.9rem; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 90px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.9rem 1rem;
}
.stat-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    line-height: 1;
    color: #1e293b;
}
.stat-val.g { color: #16a34a; }
.stat-val.y { color: #d97706; }
.stat-val.r { color: #dc2626; }
.stat-lbl {
    font-size: 0.65rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.25rem;
}

.warn-box {
    background: #fff1f2;
    border: 1px solid #fecdd3;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    font-size: 0.8rem;
    color: #be123c;
    margin: 0.5rem 0;
}
.ok-box {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    font-size: 0.8rem;
    color: #15803d;
    margin: 0.5rem 0;
}

.empty {
    height: 220px;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    border: 1.5px dashed #e2e8f0;
    border-radius: 10px;
    color: #cbd5e1;
    font-size: 0.82rem;
    gap: 7px;
    background: #f8fafc;
}
.empty-ico { font-size: 1.8rem; opacity: 0.5; }

div[data-testid="stFileUploader"] {
    background: #f8fafc !important;
    border: 1.5px dashed #cbd5e1 !important;
    border-radius: 10px !important;
}

div[data-testid="stButton"] > button {
    background: #16a34a !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.2rem !important;
    width: 100% !important;
}
div[data-testid="stButton"] > button:hover { background: #15803d !important; }

button[data-baseweb="tab"] {
    background: transparent !important;
    color: #94a3b8 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #16a34a !important;
    border-bottom: 2px solid #16a34a !important;
}

.a-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.a-card h4 {
    font-size: 0.72rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 0 0 0.7rem 0;
    font-family: 'Space Grotesk', sans-serif;
}
.a-row {
    display: flex;
    justify-content: space-between;
    padding: 0.35rem 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 0.8rem;
}
.a-row:last-child { border-bottom: none; }
.a-k { color: #94a3b8; }
.a-v { color: #1e293b; font-weight: 500; }

.live-pill {
    display: inline-flex; align-items: center; gap: 5px;
    background: #fff1f2;
    border: 1px solid #fecdd3;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.7rem;
    color: #dc2626;
    font-weight: 500;
    margin-bottom: 0.8rem;
}

.hist-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.8rem;
}
.hist-meta { color: #94a3b8; font-size: 0.72rem; }

.metric-img-wrap {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

SUPPORTED_FORMATS = ["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp", "jp2", "gif", "jfif", "jpe", "pjpeg", "pjp"]

@st.cache_resource(show_spinner=False)
def load_model(model_path):
    from ultralytics import YOLO
    return YOLO(model_path)

def run_inference(model, image, conf, iou):
    return model.predict(source=image, conf=conf, iou=iou, task="segment", verbose=False)[0]

def open_image(f):
    try:
        img = Image.open(f)
        if img.mode not in ("RGB",):
            img = img.convert("RGB")
        return img
    except Exception as e:
        st.error(f"Cannot open image: {e}")
        return None

def draw(result, alpha=0.45):
    img = result.orig_img.copy()
    if result.masks is not None:
        h, w = img.shape[:2]
        combined_mask = np.zeros((h, w), dtype=bool)
        for m in result.masks.data.cpu().numpy():
            mr = cv2.resize(m, (w, h))
            combined_mask |= (mr > 0.5)
        # Only tint the masked pixels - everything else stays the original, full-brightness photo
        red_layer = np.zeros_like(img)
        red_layer[:, :] = [220, 50, 50]
        blended = cv2.addWeighted(red_layer, alpha, img, 1 - alpha, 0)
        img[combined_mask] = blended[combined_mask]
    if result.boxes is not None:
        for box in result.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            cf = float(box.conf[0])
            cv2.rectangle(img,(x1,y1),(x2,y2),(22,163,74),2)
            lbl = f"Deforestation {cf:.0%}"
            (tw,th),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(img,(x1,y1-th-8),(x1+tw+6,y1),(22,163,74),-1)
            cv2.putText(img,lbl,(x1+3,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1)
    return img

def draw_frame(frame, result, alpha=0.45):
    img = frame.copy()
    if result.masks is not None:
        h, w = img.shape[:2]
        combined_mask = np.zeros((h, w), dtype=bool)
        for m in result.masks.data.cpu().numpy():
            mr = cv2.resize(m, (w, h))
            combined_mask |= (mr > 0.5)
        red_layer = np.zeros_like(img)
        red_layer[:, :] = [220, 50, 50]
        blended = cv2.addWeighted(red_layer, alpha, img, 1 - alpha, 0)
        img[combined_mask] = blended[combined_mask]
    if result.boxes is not None:
        for box in result.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            cf = float(box.conf[0])
            cv2.rectangle(img,(x1,y1),(x2,y2),(22,163,74),2)
            lbl = f"Deforestation {cf:.0%}"
            (tw,th),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(img,(x1,y1-th-8),(x1+tw+6,y1),(22,163,74),-1)
            cv2.putText(img,lbl,(x1+3,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1)
    n = len(result.boxes) if result.boxes else 0
    cv2.circle(img,(18,18),7,(220,38,38),-1)
    cv2.putText(img,"LIVE",(30,24),cv2.FONT_HERSHEY_SIMPLEX,0.52,(220,38,38),2)
    return img, n

def get_metrics(result):
    n = len(result.boxes) if result.boxes else 0
    pct = 0.0
    if result.masks is not None:
        combined = np.zeros(result.orig_img.shape[:2], dtype=np.float32)
        for m in result.masks.data.cpu().numpy():
            h,w = combined.shape
            combined = np.maximum(combined, cv2.resize(m,(w,h)))
        pct = float(combined.mean()) * 100
    sev = "Low" if pct < 15 else "Medium" if pct < 40 else "High"
    cls = "g" if pct < 15 else "y" if pct < 40 else "r"
    return n, pct, sev, cls


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-header">
        <div class="sb-logo">Deforest<em>Watch</em></div>
        <div class="sb-sub">🛰️ Satellite Intelligence Platform</div>
        <div class="sb-badge">&#9679; &nbsp;YOLOv8 Instance Segmentation</div>
    </div>
    """, unsafe_allow_html=True)

    hist_count = len(load_history())
    st.markdown(f"""
    <div class="sb-stats">
        <div class="sb-stat"><div class="sb-stat-val">423</div><div class="sb-stat-lbl">Images</div></div>
        <div class="sb-stat"><div class="sb-stat-val">1</div><div class="sb-stat-lbl">Class</div></div>
        <div class="sb-stat"><div class="sb-stat-val">{hist_count}</div><div class="sb-stat-lbl">Scans</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section">🤖 Model</div>', unsafe_allow_html=True)
    src = st.radio("Model source", ["Use default path", "Upload weights (.pt)"], label_visibility="collapsed")
    model = None

    if src == "Upload weights (.pt)":
        ptf = st.file_uploader("Weights file", type=["pt"])
        if ptf:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
            tmp.write(ptf.read()); tmp.flush()
            with st.spinner("Loading…"):
                model = load_model(tmp.name)
            st.session_state["model"] = model
            st.success("Model loaded ✓")
    else:
        path = st.text_input("Weights path", value="best.pt", label_visibility="collapsed")
        if st.button("⚡ Load Model"):
            if os.path.exists(path):
                with st.spinner("Loading model…"):
                    model = load_model(path)
                st.session_state["model"] = model
                st.success("✓ Model ready!")
            else:
                st.error("File not found.")

    if "model" in st.session_state:
        model = st.session_state["model"]
        st.markdown('<div class="ok-box">✅ Model loaded and ready</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section">⚙️ Inference Settings (TEST-V2)</div>', unsafe_allow_html=True)
    conf  = st.slider("Confidence threshold (min 0.005)", 0.005, 0.95, 0.01, 0.005)
    iou   = st.slider("IoU (NMS)", 0.10, 0.95, 0.45, 0.05)
    alpha = st.slider("Mask opacity", 0.10, 0.90, 0.45, 0.05)

    st.markdown("""
    <div class="sb-tip">
    🌿 <b>Tip:</b> Lower confidence threshold to detect more regions.
    Use satellite or aerial images for best results.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section">📁 Supported Formats</div>', unsafe_allow_html=True)
    st.markdown('<div class="ftags"><span class="ftag">.jpg</span><span class="ftag">.png</span><span class="ftag">.tif</span><span class="ftag">.tiff</span><span class="ftag">.bmp</span><span class="ftag">.webp</span><span class="ftag">.jp2</span><span class="ftag">.gif</span></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-footer">
        <div class="sb-footer-logo">🌳 DeforestWatch v1.0</div>
        <div class="sb-footer-sub">
            Awais Ali Shah &amp; Nihab Khan<br>
            Supervisor: Arbab Waseem Abbas<br>
            Univ. of Agriculture Peshawar<br>
            ICS / IT · 2026
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-tag">🛰️ &nbsp;Satellite Intelligence Platform</div>
  <h1>Deforest<em>Watch</em></h1>
  <p>Real-time deforestation detection using YOLOv8 instance segmentation on satellite and aerial imagery.</p>
  <div class="hero-pills">
    <div class="hero-pill">&#9679;&nbsp; Live Detection Ready</div>
    <div class="hero-pill">🌍&nbsp; Satellite Imagery</div>
    <div class="hero-pill">🤖&nbsp; YOLOv8 AI</div>
    <div class="hero-pill">📊&nbsp; Real-time Analysis</div>
  </div>
</div>
""", unsafe_allow_html=True)

t1, t2, t3, t4, t5, t6 = st.tabs([
    "  🛰 Analyze Image  ",
    "  📂 Batch Processing  ",
    "  📷 Live Detection  ",
    "  📊 Model Performance  ",
    "  🕓 Detection History  ",
    "  ℹ About  "
])


# ── Tab 1 — Analyze Image ──────────────────────────────────────────────────────
with t1:
    L, R = st.columns(2, gap="large")
    with L:
        st.markdown('<div class="panel"><div class="panel-title">📸 Input Image</div>', unsafe_allow_html=True)
        up = st.file_uploader("img", type=SUPPORTED_FORMATS, label_visibility="collapsed")
        if up:
            pil = open_image(up)
            if pil:
                arr = np.array(pil)
                st.image(pil, use_container_width=True)
                st.markdown(f'<div style="font-size:0.72rem;color:#94a3b8;margin-top:4px;">📄 {up.name} &nbsp;·&nbsp; {up.size/1024:.1f} KB &nbsp;·&nbsp; {pil.size[0]}×{pil.size[1]}px</div>', unsafe_allow_html=True)
                btn = st.button("🔍 Run Detection →", disabled=(model is None))
                if not model:
                    st.markdown('<div class="warn-box">⚠ Load model in sidebar first</div>', unsafe_allow_html=True)
            else:
                btn = False
        else:
            st.markdown('<div class="empty"><div class="empty-ico">🛰️</div><span>Upload a satellite image</span><span style="font-size:0.72rem;color:#e2e8f0;">JPG · PNG · TIF · BMP · WebP · JP2</span></div>', unsafe_allow_html=True)
            btn = False
        st.markdown('</div>', unsafe_allow_html=True)

    with R:
        st.markdown('<div class="panel"><div class="panel-title">🔍 Detection Output</div>', unsafe_allow_html=True)
        if up and "last_res" in st.session_state:
            res = st.session_state["last_res"]
            st.image(draw(res, alpha), use_container_width=True)
            n, pct, sev, cls = get_metrics(res)
            st.markdown(f"""
            <div class="stats">
              <div class="stat-card"><div class="stat-val {cls}">{n}</div><div class="stat-lbl">Regions</div></div>
              <div class="stat-card"><div class="stat-val {cls}">{pct:.1f}%</div><div class="stat-lbl">Area Affected</div></div>
              <div class="stat-card"><div class="stat-val {cls}">{sev}</div><div class="stat-lbl">Severity</div></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty"><div class="empty-ico">🔍</div><span>Results appear here after detection</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if up and model and btn:
        with st.spinner("Running YOLOv8 inference…"):
            t0 = time.time()
            res = run_inference(model, arr, conf, iou)
            elapsed = time.time() - t0
        st.session_state["last_res"] = res
        n, pct, sev, _ = get_metrics(res)
        save_history_entry({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file": up.name,
            "detections": n,
            "area_pct": round(pct, 2),
            "severity": sev,
            "time_sec": round(elapsed, 2)
        })
        st.success(f"✅ Detection complete in {elapsed:.2f}s")
        st.rerun()


# ── Tab 2 — Batch Processing ───────────────────────────────────────────────────
with t2:
    st.markdown('<div class="panel"><div class="panel-title">📂 Batch Processing</div>', unsafe_allow_html=True)
    if not model:
        st.markdown('<div class="warn-box">⚠ Load model in sidebar first</div>', unsafe_allow_html=True)
    bfs = st.file_uploader("imgs", type=SUPPORTED_FORMATS, accept_multiple_files=True, label_visibility="collapsed")
    if bfs and model:
        if st.button("🔍 Run Batch Detection →"):
            rows = []
            prog = st.progress(0)
            cols = st.columns(3)
            for i, f in enumerate(bfs):
                pil = open_image(f)
                if not pil: continue
                img = np.array(pil)
                res = run_inference(model, img, conf, iou)
                ann = draw(res, alpha)
                n, pct, sev, _ = get_metrics(res)
                with cols[i % 3]:
                    st.image(ann, caption=f.name, use_container_width=True)
                    st.caption(f"Regions: {n} · Area: {pct:.1f}%")
                rows.append({"File": f.name, "Format": f.name.split(".")[-1].upper(), "Detections": n, "Area (%)": round(pct,2), "Severity": sev})
                save_history_entry({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "file": f.name,
                    "detections": n,
                    "area_pct": round(pct, 2),
                    "severity": sev,
                    "time_sec": None
                })
                prog.progress((i+1)/len(bfs))
            prog.empty()
            st.success("✅ Batch complete!")
            import pandas as pd
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.download_button("⬇ Download CSV Report", df.to_csv(index=False).encode(), "deforestation_report.csv", "text/csv")
    st.markdown('</div>', unsafe_allow_html=True)


# ── Tab 3 — Live Detection ─────────────────────────────────────────────────────
with t3:
    st.markdown('<div class="panel"><div class="panel-title">📷 Live Webcam Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="live-pill">&#9679;&nbsp; Webcam Feed</div>', unsafe_allow_html=True)
    st.markdown('<div class="ok-box">🌿 Point your webcam at a printed satellite image or phone screen showing forest imagery. The model will detect deforestation in real time.</div>', unsafe_allow_html=True)

    if not model:
        st.markdown('<div class="warn-box">⚠ Load model in sidebar first</div>', unsafe_allow_html=True)
    else:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("▶ Start Camera"):
                st.session_state["live"] = True
        with c2:
            if st.button("⏹ Stop Camera"):
                st.session_state["live"] = False

        if st.session_state.get("live", False):
            fph = st.empty()
            sph = st.empty()
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.markdown('<div class="warn-box">❌ Webcam not found. Make sure it is connected.</div>', unsafe_allow_html=True)
                st.session_state["live"] = False
            else:
                total = 0; frames = 0
                while st.session_state.get("live", False):
                    ret, frame = cap.read()
                    if not ret: break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = run_inference(model, rgb, conf, iou)
                    ann, n = draw_frame(rgb, res, alpha)
                    frames += 1; total += n
                    fph.image(ann, channels="RGB", use_container_width=True)
                    sph.markdown(f"""
                    <div class="stats">
                      <div class="stat-card"><div class="stat-val {'r' if n>0 else 'g'}">{n}</div><div class="stat-lbl">This Frame</div></div>
                      <div class="stat-card"><div class="stat-val">{frames}</div><div class="stat-lbl">Frames</div></div>
                      <div class="stat-card"><div class="stat-val y">{total}</div><div class="stat-lbl">Total Found</div></div>
                    </div>""", unsafe_allow_html=True)
                cap.release()
                fph.empty()
                if frames > 0:
                    save_history_entry({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "file": f"Live session ({frames} frames)",
                        "detections": total,
                        "area_pct": None,
                        "severity": "—",
                        "time_sec": None
                    })
                st.info("Camera stopped.")
        else:
            st.markdown('<div class="empty"><div class="empty-ico">📷</div><span>Click Start Camera to begin live detection</span></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ── Tab 4 — Model Performance ──────────────────────────────────────────────────
with t4:
    st.markdown('<div class="panel"><div class="panel-title">📊 Model Performance</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="stats" style="margin-bottom:1.2rem;">
      <div class="stat-card"><div class="stat-val g">0.87</div><div class="stat-lbl">mAP@0.5</div></div>
      <div class="stat-card"><div class="stat-val g">0.62</div><div class="stat-lbl">mAP@0.5:0.95</div></div>
      <div class="stat-card"><div class="stat-val">0.84</div><div class="stat-lbl">Precision</div></div>
      <div class="stat-card"><div class="stat-val">0.81</div><div class="stat-lbl">Recall</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:1rem;">⚠ Replace these example values with your actual training metrics from <code>results.csv</code> / <code>results.png</code> generated by Ultralytics after training in Colab.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section" style="margin-top:1rem;">Confusion Matrix</div>', unsafe_allow_html=True)
    cm_path = st.text_input("Path to confusion_matrix.png", value="runs/segment/train/confusion_matrix.png")
    if os.path.exists(cm_path):
        st.markdown('<div class="metric-img-wrap">', unsafe_allow_html=True)
        st.image(cm_path, use_container_width=True, caption="Confusion Matrix")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="warn-box">⚠ confusion_matrix.png not found at this path. After training in Colab, download it from <code>runs/segment/train/confusion_matrix.png</code> and place it next to app.py, or update the path above.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Training Curves (results.png)</div>', unsafe_allow_html=True)
    res_path = st.text_input("Path to results.png", value="runs/segment/train/results.png")
    if os.path.exists(res_path):
        st.markdown('<div class="metric-img-wrap">', unsafe_allow_html=True)
        st.image(res_path, use_container_width=True, caption="Training Loss / Metric Curves")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="warn-box">⚠ results.png not found at this path. Download it from your Colab training run and place it next to app.py.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Other Training Plots</div>', unsafe_allow_html=True)
    other_plots = ["BoxPR_curve.png", "MaskPR_curve.png", "BoxF1_curve.png", "MaskF1_curve.png"]
    cols = st.columns(2)
    for i, p in enumerate(other_plots):
        full = os.path.join(os.path.dirname(res_path) if os.path.dirname(res_path) else ".", p)
        with cols[i % 2]:
            if os.path.exists(full):
                st.image(full, caption=p, use_container_width=True)
            else:
                st.markdown(f'<div class="empty" style="height:140px;"><span style="font-size:0.75rem;">{p} not found</span></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ── Tab 5 — Detection History ──────────────────────────────────────────────────
with t5:
    st.markdown('<div class="panel"><div class="panel-title">🕓 Detection History</div>', unsafe_allow_html=True)
    st.markdown('<div class="ok-box">📌 History is saved to <code>detection_history.json</code> next to app.py — it stays even after closing or restarting the app.</div>', unsafe_allow_html=True)

    history = load_history()

    if not history:
        st.markdown('<div class="empty"><div class="empty-ico">🕓</div><span>No detections yet — run a detection to see history here</span></div>', unsafe_allow_html=True)
    else:
        import pandas as pd
        df_hist = pd.DataFrame(history)
        st.markdown(f"""
        <div class="stats" style="margin-bottom:1rem;">
          <div class="stat-card"><div class="stat-val g">{len(history)}</div><div class="stat-lbl">Total Scans</div></div>
          <div class="stat-card"><div class="stat-val">{sum(h.get('detections',0) or 0 for h in history)}</div><div class="stat-lbl">Total Detections</div></div>
          <div class="stat-card"><div class="stat-val y">{sum(1 for h in history if h.get('severity')=='High')}</div><div class="stat-lbl">High Severity</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(df_hist, use_container_width=True, height=400)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇ Download Full History CSV", df_hist.to_csv(index=False).encode(), "detection_history.csv", "text/csv")
        with c2:
            if st.button("🗑 Clear History"):
                clear_history()
                st.success("History cleared!")
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# ── Tab 6 — About ──────────────────────────────────────────────────────────────
with t6:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
        <div class="a-card"><h4>🛰 Project Details</h4>
        <div class="a-row"><span class="a-k">Title</span><span class="a-v">Deforestation Detection</span></div>
        <div class="a-row"><span class="a-k">Model</span><span class="a-v">YOLOv8n-seg</span></div>
        <div class="a-row"><span class="a-k">Dataset</span><span class="a-v">COCO Format · ~423 images</span></div>
        <div class="a-row"><span class="a-k">Training</span><span class="a-v">Google Colab (GPU)</span></div>
        <div class="a-row"><span class="a-k">Framework</span><span class="a-v">PyTorch + Ultralytics</span></div>
        <div class="a-row"><span class="a-k">Interface</span><span class="a-v">Streamlit</span></div>
        <div class="a-row"><span class="a-k">Formats</span><span class="a-v">JPG · PNG · TIF · BMP · WebP · JP2</span></div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="a-card"><h4>👥 Team</h4>
        <div class="a-row"><span class="a-k">Student</span><span class="a-v">Awais Ali Shah</span></div>
        <div class="a-row"><span class="a-k">Partner</span><span class="a-v">Nihab Khan</span></div>
        <div class="a-row"><span class="a-k">Supervisor</span><span class="a-v">Arbab Waseem Abbas</span></div>
        <div class="a-row"><span class="a-k">Institution</span><span class="a-v">Univ. of Agriculture Peshawar</span></div>
        <div class="a-row"><span class="a-k">Department</span><span class="a-v">ICS / IT</span></div>
        <div class="a-row"><span class="a-k">Year</span><span class="a-v">2026</span></div>
        </div>""", unsafe_allow_html=True)
    st.markdown('<div class="ok-box" style="margin-top:0.5rem;">🌍 This system uses deep learning to identify deforested regions in satellite imagery, enabling rapid large-scale environmental monitoring and supporting conservation efforts in Pakistan and beyond.</div>', unsafe_allow_html=True)
