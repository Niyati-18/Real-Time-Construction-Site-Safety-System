import streamlit as st
import requests
import pandas as pd
import time
from datetime import datetime

# --------------------
# CONFIG
# --------------------
st.set_page_config(page_title="RTC3S Safety Dashboard", layout="wide")

BACKEND = "http://127.0.0.1:8000"
STREAM_URL = f"http://127.0.0.1:8000/stream"
INFER_URL = f"http://127.0.0.1:8000/infer"

# --------------------
# HEADER
# --------------------
st.title("🦺 RTC3S — Real-Time Construction Site Safety Dashboard")
st.caption("YOLOv8 + FastAPI + Streamlit (Helmet / No-Helmet Monitoring)")

# --------------------
# SIDEBAR CONTROLS
# --------------------
st.sidebar.header("Controls")
refresh_sec = st.sidebar.slider("Refresh interval (seconds)", 1, 10, 2)
conf_note = st.sidebar.info("If false helmet detections happen, increase confidence in backend code (conf=0.6/0.7).")

# --------------------
# LAYOUT
# --------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live CCTV Feed (Annotated)")
    # Streamlit can display MJPEG stream via st.image
    st.image(STREAM_URL, use_container_width=True)

with col2:
    st.subheader("📊 Live PPE Metrics")

    helmet_metric = st.empty()
    nohelmet_metric = st.empty()
    alert_box = st.empty()

    st.subheader("📝 Violation Log")
    log_table = st.empty()

# --------------------
# SESSION STATE LOG
# --------------------
if "log" not in st.session_state:
    st.session_state.log = []

# --------------------
# LOOP (updates metrics + log)
# --------------------
while True:
    try:
        r = requests.get(INFER_URL, timeout=5)
        data = r.json()

        helmet = data.get("helmet", 0)
        no_helmet = data.get("no_helmet", 0)

        helmet_metric.metric("✅ Helmet Detected", helmet)
        nohelmet_metric.metric("⚠️ No Helmet Detected", no_helmet)

        # Alerts
        if no_helmet > 0:
            alert_box.error(f"🚨 ALERT: {no_helmet} worker(s) without helmet detected!")
        else:
            alert_box.success("✅ No violations detected")

        # Append to log
        st.session_state.log.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "helmet": helmet,
            "no_helmet": no_helmet
        })

        # Keep last 30 entries
        st.session_state.log = st.session_state.log[-30:]

        df = pd.DataFrame(st.session_state.log)
        log_table.dataframe(df, use_container_width=True, hide_index=True)

    except Exception as e:
        alert_box.warning(f"Backend not reachable or error: {e}")

    time.sleep(refresh_sec)