import streamlit as st
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import cv2
except ImportError:
    st.set_page_config(page_title="SafeEdge", page_icon="⚠️", layout="wide")

    # Initialize session state immediately
    state = st.session_state
    st.error(
        "OpenCV is not installed in the active Python environment.\n\n"
        "Activate the project virtual environment and install dependencies with:\n"
        "1) .venv\\Scripts\\activate\n"
        "2) pip install -r requirements.txt\n\n"
        "Then run `streamlit run app.py` again."
    )
    st.stop()

state = st.session_state
from fatigue_detector import analyze_frame
from alerts import trigger_alert
from database import log_event, fetch_recent_events

BASE_DIR = Path(__file__).parent
LOGO = "assets/logo.svg"

st.set_page_config(page_title="SafeEdge", page_icon="⚠️", layout="wide")

PAGE_STYLE = """
<style>
body {
    background-color: #121212;
    color: #e0e0e0;
}
section.main {
    background: #1E1E1E;
}
.css-1d391kg {
    background-color:#1E1E1E;
}
.stButton>button {
    background-color:#2F5D8C;
    color:#ffffff;
}
</style>
"""
st.markdown(PAGE_STYLE, unsafe_allow_html=True)

st.image(LOGO, width=240)
st.markdown("# SAFEEDGE")
st.markdown("### Real-Time Operator Fatigue Monitoring")

col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("Live Operator Video")
    video_display = st.image(np.zeros((480, 640, 3), dtype=np.uint8), channels="BGR")

with col2:
    st.subheader("System Health")
    health_cpu = st.progress(0)
    health_camera = st.empty()
    health_frame = st.empty()

with st.expander("Demo Mode / Controls"):
    demo_mode = st.checkbox("Enable demo mode", value=False)
    camera_id = st.number_input("Webcam ID", min_value=0, max_value=5, value=0)
    ear_thresh = st.slider("Eye Aspect Ratio Threshold", min_value=0.10, max_value=0.40, value=0.25, step=0.01)
    yawn_thresh = st.slider("Yawn Detection Threshold", min_value=0.30, max_value=1.00, value=0.60, step=0.05)
    tilt_thresh = st.slider("Head Tilt Threshold", min_value=0.10, max_value=0.60, value=0.35, step=0.05)
    if st.button("Reset Fatigue Score"):
        st.session_state["fatigue_score"] = 0
        st.session_state["eye_closed_frames"] = 0
        st.session_state["yawn_count"] = 0
        st.session_state["tilt_frames"] = 0
        st.session_state["last_status"] = "SAFE"
        st.session_state["last_alert_level"] = "SAFE"

st.sidebar.title("Fatigue Dashboard")

if "fatigue_score" not in state:
    state["fatigue_score"] = 0
    state["eye_closed_frames"] = 0
    state["yawn_count"] = 0
    state["tilt_frames"] = 0
    state["last_status"] = "SAFE"
    state["last_alert_level"] = "SAFE"
    state["demo_counter"] = 0
    state["yawn_active"] = False
    state["camera_id"] = camera_id
    state["cap"] = cv2.VideoCapture(camera_id)
    state["cap"].set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    state["cap"].set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if state.get("camera_id") != camera_id:
    if state.get("cap") is not None and state["cap"].isOpened():
        state["cap"].release()
    state["camera_id"] = camera_id
    state["cap"] = cv2.VideoCapture(camera_id)
    state["cap"].set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    state["cap"].set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cap = state["cap"]

if not cap.isOpened():
    st.error("Unable to access the webcam. Check camera permissions and retry.")
else:
    if demo_mode:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (30, 30, 30)
        cv2.putText(frame, "DEMO MODE ACTIVE", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
        noise = np.random.randint(0, 30, (480, 640, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        if state["demo_counter"] % 15 == 0:
            state["fatigue_score"] = min(100, state["fatigue_score"] + 6)
        if state["demo_counter"] % 30 == 0:
            state["eye_closed_frames"] += 1
            state["tilt_frames"] += 1
        state["demo_counter"] += 1
        analysis = {
            "frame": frame,
            "landmarks": [],
            "fatigue_score": state["fatigue_score"],
            "eye_closed_frames": state["eye_closed_frames"],
            "yawn_count": state["yawn_count"],
            "tilt_frames": state["tilt_frames"],
            "status": "CRITICAL" if state["fatigue_score"] >= 61 else "WARNING" if state["fatigue_score"] >= 31 else "SAFE",
            "alert": "DEMO",
        }
    else:
        ret, frame = cap.read()
        if not ret:
            st.warning("No video frame received from webcam.")
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        analysis = analyze_frame(frame, state, ear_thresh, yawn_thresh, tilt_thresh)
        state.update({
            "fatigue_score": analysis["fatigue_score"],
            "eye_closed_frames": analysis["eye_closed_frames"],
            "yawn_count": analysis["yawn_count"],
            "tilt_frames": analysis["tilt_frames"],
        })

    annotated_frame = analysis["frame"].copy()
    if analysis["landmarks"]:
        left_eye, right_eye, mouth, nose_tip, chin = analysis["landmarks"]
        for pts in [left_eye, right_eye, mouth]:
            for p in pts:
                cv2.circle(annotated_frame, p, 3, (255, 215, 0), -1)
        cv2.line(annotated_frame, nose_tip, chin, (0, 191, 255), 2)

    fatigue_score = analysis["fatigue_score"]
    status = analysis["status"]
    alert = analysis["alert"]

    if alert and alert != "DEMO" and status != state.get("last_alert_level"):
        if status == "WARNING":
            trigger_alert("WARNING", fatigue_score)
        elif status == "CRITICAL":
            trigger_alert("CRITICAL", fatigue_score)
        state["last_alert_level"] = status

    if status == "SAFE":
        status_color = "#4CAF50"
        status_text = "SAFE"
    elif status == "WARNING":
        status_color = "#FFC107"
        status_text = "WARNING"
    else:
        status_color = "#D32F2F"
        status_text = "CRITICAL"

    video_display.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

    gauge_html = f"""
    <div style='background:#222222;padding:18px;border-radius:18px;border:1px solid #333;'>
      <div style='font-size:14px;color:#CCCCCC;margin-bottom:10px;'>Fatigue Gauge</div>
      <div style='position:relative;width:100%;height:24px;background:#333;border-radius:12px;'>
        <div style='width:{fatigue_score}%;height:100%;border-radius:12px;background:linear-gradient(90deg, #FFC107, #D32F2F);'></div>
        <div style='position:absolute;top:0;left:50%;transform:translateX(-50%);font-size:12px;color:#FFFFFF;'>{fatigue_score}%</div>
      </div>
    </div>
    """

    st.markdown("---")
    col_a, col_b, col_c = st.columns([1.5, 1, 1])
    with col_a:
        st.markdown(f"<div style='background:#2F5D8C;padding:20px;border-radius:16px;'>"
                    f"<h3 style='color:#FFC107;margin-bottom:8px;'>Fatigue Score</h3>"
                    f"<h1 style='color:#FFFFFF;margin:0;'>{fatigue_score}</h1>"
                    f"<p style='color:#B0BEC5;margin:0;'>Dynamic fatigue index 0-100</p>"
                    f"</div>", unsafe_allow_html=True)
        st.markdown(gauge_html, unsafe_allow_html=True)
    with col_b:
        st.markdown(f"<div style='background:#1f2937;padding:20px;border-radius:16px;'>"
                    f"<h3 style='color:#FFC107;margin-bottom:8px;'>Current Status</h3>"
                    f"<h1 style='color:{status_color};margin:0;'>{status_text}</h1>"
                    f"<p style='color:#B0BEC5;margin-top:10px;'>""" +
                    ("Operator stable" if status == "SAFE" else "Fatigue signs detected" if status == "WARNING" else "Critical fatigue alert") +
                    "</p></div>", unsafe_allow_html=True)
    with col_c:
        st.markdown(f"<div style='background:#262626;padding:20px;border-radius:16px;'>"
                    f"<h3 style='color:#FFC107;margin-bottom:8px;'>Last Alert</h3>"
                    f"<p style='color:#FFFFFF;font-size:18px;margin:0;'>{alert or 'None'}</p>"
                    f"<p style='color:#B0BEC5;margin-top:10px;'>""" +
                    ("Demo simulation" if alert == "DEMO" else "Real-time fatigue tracking") +
                    "</p></div>", unsafe_allow_html=True)

    if state.get("last_status") != status:
        log_event(status, fatigue_score, status, f"Status changed to {status}")
        state["last_status"] = status

    st.markdown("### Alert History")
    recent_events = fetch_recent_events(15)
    if recent_events:
        st.table([{
            "Timestamp": row[0],
            "Event Type": row[1],
            "Score": row[2],
            "Alert Level": row[3],
            "Details": row[4],
        } for row in recent_events])
    else:
        st.info("No events logged yet.")

    st.markdown("### System Health Panel")
    st.markdown(f"**Camera Status:** {'Connected' if cap.isOpened() else 'Disconnected'}  ")
    st.markdown(f"**Last Update:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    st.markdown(f"**Live Feed:** {camera_id}  ")

 # cap.release()
