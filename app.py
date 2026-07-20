import streamlit as st
import numpy as np
import pandas as pd
import cv2
import time
import os
from datetime import datetime
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# Set Page Config immediately as the first Streamlit command
st.set_page_config(
    page_title="SafeEdge Operator Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Global CSS for Parent App Layout
st.markdown("""
<style>
/* Remove standard Streamlit spaces */
.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
    padding-left: 2rem;
    padding-right: 2rem;
}
[data-testid="stHeader"] {
    background-color: rgba(0,0,0,0);
}
/* Main App Theme background */
.stApp {
    background-color: #070B19;
    background-image: radial-gradient(at 50% 0%, #0c1a3b 0px, transparent 65%);
    color: #ffffff;
    font-family: 'Inter', 'Outfit', 'Segoe UI', sans-serif;
}
/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 15px;
}
.stTabs [data-baseweb="tab"] {
    background-color: rgba(16, 28, 62, 0.4);
    border: 1px solid #1c2e56;
    border-radius: 6px 6px 0 0;
    color: #8b9bb4;
    padding: 8px 24px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background-color: #101c3e !important;
    border-color: #00b4d8 !important;
    color: #00b4d8 !important;
}
</style>
""", unsafe_allow_html=True)

# Imports from project modules
try:
    from fatigue_detector import analyze_frame
    from alerts import trigger_alert
    from database import log_event, fetch_recent_events
except ImportError:
    st.error("Project helper modules (fatigue_detector.py, alerts.py, database.py) could not be loaded.")
    st.stop()

# Initialize Session States
state = st.session_state
if "fatigue_score" not in state:
    state["fatigue_score"] = 0
if "eye_closed_frames" not in state:
    state["eye_closed_frames"] = 0
if "yawn_count" not in state:
    state["yawn_count"] = 0
if "yawn_frames" not in state:
    state["yawn_frames"] = 0
if "tilt_frames" not in state:
    state["tilt_frames"] = 0
if "head_posture" not in state:
    state["head_posture"] = "Forward"
if "last_status" not in state:
    state["last_status"] = "SAFE"
if "last_alert_level" not in state:
    state["last_alert_level"] = "SAFE"
if "session_history" not in state:
    state["session_history"] = []
if "frame_counter" not in state:
    state["frame_counter"] = 0
if "start_time" not in state:
    state["start_time"] = time.time()
if "voice_enabled" not in state:
    state["voice_enabled"] = True
if "beep_enabled" not in state:
    state["beep_enabled"] = True

# Helper: Camera Capture Object Manager
def get_camera(cam_id):
    if "cap" not in state or state.get("current_camera_id") != cam_id:
        if "cap" in state and state["cap"] is not None:
            try:
                state["cap"].release()
            except Exception:
                pass
        cap = cv2.VideoCapture(cam_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        state["cap"] = cap
        state["current_camera_id"] = cam_id
    return state["cap"]

# ----------------- TOP HEADER SECTION (HTML) -----------------
header_html = """
<div style="display: flex; justify-content: space-between; align-items: center; background-color: #050814; border-bottom: 2px solid #1c2e56; padding: 10px 20px; font-family: 'Inter', sans-serif; border-radius: 8px;">
  <div style="display: flex; align-items: center; gap: 15px;">
    <!-- TATA Logo Mock -->
    <div style="background-color: #005a9c; color: white; padding: 5px 12px; border-radius: 4px; font-weight: 900; font-size: 16px; font-family: sans-serif; letter-spacing: 2px;">TATA</div>
    <div style="font-size: 24px; font-weight: 800; color: #ffffff; letter-spacing: 1px;">SafeEdge</div>
    <!-- Shield Warning Icon -->
    <svg width="24" height="24" viewBox="0 0 24 24" fill="#ffb703">
      <path d="M12 2L3 5v6c0 5.5 3.8 10.7 9 12 5.2-1.3 9-6.5 9-12V5l-9-3zm0 15c-.5 0-1-.5-1-1s.5-1 1-1 1 .5 1 1-.5 1-1 1zm1-4h-2V7h2v6z"/>
    </svg>
    <div style="font-size: 13px; color: #8b9bb4; border-left: 1px solid #1c2e56; padding-left: 15px; line-height: 1.3;">
      Real-Time Operator Fatigue Monitoring System<br/>for Industrial Heavy Machinery
    </div>
  </div>
  <div style="display: flex; align-items: center; gap: 15px;">
    <div style="background-color: #ffb703; color: #000000; padding: 6px 15px; font-weight: 800; font-size: 12px; clip-path: polygon(0 0, 100% 0, 90% 100%, 0 100%); letter-spacing: 1px; font-family: sans-serif;">
      WORKING DEMO
    </div>
  </div>
</div>
"""
st.components.v1.html(header_html, height=80)

# ----------------- TABS SETUP -----------------
tab_control, tab_analytics = st.tabs(["Control Center", "Reports & Analytics"])

# Create placeholders for dynamic values update
with tab_control:
    col_left, col_center, col_right = st.columns([3, 6, 3])
    
    with col_left:
        left_panel_placeholder = st.empty()
        
    with col_center:
        # Camera visual stream feed
        video_feed_placeholder = st.empty()
        
        # Capture settings & toggles
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        col_c1, col_c2, col_c3 = st.columns([1.5, 1, 1.2])
        with col_c1:
            run_system = st.checkbox("Active Monitor Mode", value=True, key="run_system_mode")
        with col_c2:
            demo_mode = st.checkbox("Demo Simulator", value=False, key="demo_mode_active")
        with col_c3:
            webcam_id = st.number_input("Webcam ID", min_value=0, max_value=5, value=0, step=1, key="webcam_id_select")
            
    with col_right:
        right_panel_placeholder = st.empty()
        
    # Bottom Module Row Placeholder
    bottom_modules_placeholder = st.empty()
    
    # Footer Section (HTML)
    footer_html = """
    <div style="display: flex; justify-content: space-between; align-items: center; background-color: #050814; padding: 10px 20px; font-family: 'Inter', sans-serif; font-size: 12px; border-top: 2px solid #1c2e56; margin-top: 20px; border-radius: 8px;">
      <div style="color: #8b9bb4;">SafeEdge &ndash; Protecting Operators, Preventing Accidents.</div>
      <div style="background-color: #101c3e; padding: 6px 20px; clip-path: polygon(10px 0%, 100% 0%, 100% 100%, 0% 100%); color: #00b4d8; font-weight: bold; font-size: 11px;">
        POWERED BY PYTHON | OPENCV | MEDIAPIPE | SQLITE
      </div>
    </div>
    """
    st.components.v1.html(footer_html, height=50)

# ----------------- REVIEWS & ANALYTICS TAB -----------------
with tab_analytics:
    st.markdown("### Safety Reports & Platform Calibration")
    
    col_chart1, col_chart2 = st.columns([1, 1])
    with col_chart1:
        trend_chart_placeholder = st.empty()
        safety_score_placeholder = st.empty()
    with col_chart2:
        freq_chart_placeholder = st.empty()
        hourly_chart_placeholder = st.empty()
        
    st.markdown("---")
    st.markdown("### Component Tuning & Threshold Calibration")
    col_tune1, col_tune2, col_tune3 = st.columns(3)
    with col_tune1:
        ear_thresh = st.slider("Eye Aspect Ratio Threshold (EAR)", min_value=0.15, max_value=0.35, value=0.22, step=0.01)
    with col_tune2:
        yawn_thresh = st.slider("Mouth Aspect Ratio Threshold (MAR)", min_value=0.45, max_value=0.85, value=0.55, step=0.01)
    with col_tune3:
        tilt_thresh = st.slider("Head Tilt Angle Threshold (Degrees)", min_value=10.0, max_value=35.0, value=15.0, step=1.0)
        
    col_act1, col_act2, col_act3 = st.columns(3)
    with col_act1:
        voice_on = st.checkbox("Enable Text-To-Speech (Voice)", value=state["voice_enabled"])
        state["voice_enabled"] = voice_on
    with col_act2:
        beep_on = st.checkbox("Enable Audio Buzzer (Beep)", value=state["beep_enabled"])
        state["beep_enabled"] = beep_on
    with col_act3:
        if st.button("Reset Session Calibration Stats"):
            state["fatigue_score"] = 0
            state["eye_closed_frames"] = 0
            state["yawn_count"] = 0
            state["yawn_frames"] = 0
            state["tilt_frames"] = 0
            state["head_posture"] = "Forward"
            state["last_status"] = "SAFE"
            state["last_alert_level"] = "SAFE"
            state["session_history"] = []
            st.success("Session fatigue statistics have been reset successfully.")
            
    st.markdown("### Operator Logs Database (Offline)")
    logs_table_placeholder = st.empty()

# ----------------- MONITORED CORE LOOP -----------------

# Demo Mock Frame Generator
def get_simulated_frame(state_score):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (12, 18, 30) # Deep blue
    
    # Grid background lines
    for y in range(0, 480, 40):
        cv2.line(frame, (0, y), (640, y), (22, 32, 52), 1)
    for x in range(0, 640, 40):
        cv2.line(frame, (x, 0), (x, 480), (22, 32, 52), 1)
        
    # Operator face scanner outline
    # Face circle
    cv2.ellipse(frame, (320, 230), (95, 130), 0, 0, 360, (50, 70, 95), 2)
    # Head mesh point connections
    cv2.circle(frame, (320, 160), 3, (0, 220, 255), -1)
    cv2.circle(frame, (320, 230), 3, (0, 220, 255), -1)
    cv2.circle(frame, (280, 210), 3, (0, 220, 255), -1)
    cv2.circle(frame, (360, 210), 3, (0, 220, 255), -1)
    cv2.circle(frame, (320, 290), 3, (0, 220, 255), -1)
    
    # Text overlays
    cv2.putText(frame, "SIMULATING OPERATOR OP-8492", (180, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 216), 1)
    cv2.putText(frame, "HARDWARE OK", (280, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 230, 118), 1)
    
    return frame

# Build dynamic Left Panel Operator Status HTML (Contains its own CSS for Iframe isolation)
def build_left_panel(f_score, posture, ear_val, mar_val, session_time_str):
    # Risk Level & Color evaluation
    if f_score < 35:
        risk_class = "risk-low"
        risk_text = "LOW"
        gauge_color = "#00e676"
    elif f_score < 65:
        risk_class = "risk-medium"
        risk_text = "MEDIUM"
        gauge_color = "#ffd600"
    elif f_score < 85:
        risk_class = "risk-high"
        risk_text = "HIGH"
        gauge_color = "#ff9100"
    else:
        risk_class = "risk-critical"
        risk_text = "CRITICAL"
        gauge_color = "#ff1744"
        
    # Semicircular Gauge Dash Offset computation (total length ~220)
    dashoffset = 220 - (220 * f_score / 100)
    
    # Normalize perclos progress bar value
    perclos_perc = int((1.0 - ear_val) * 100) if ear_val > 0 else 0
    perclos_perc = max(0, min(100, perclos_perc))
    
    yawn_detected_str = "Yes" if mar_val > 0.55 else "No"
    yawn_detected_color = "#ff1744" if yawn_detected_str == "Yes" else "#00e676"
    
    posture_color = "#00e676" if posture == "Forward" else "#ffd600" if "Looking" in posture else "#ff1744"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    body {{
        background-color: transparent;
        color: #ffffff;
        font-family: 'Inter', 'Outfit', sans-serif;
        margin: 0;
        padding: 0;
    }}
    .panel-card {{
        background: rgba(11, 20, 43, 0.85);
        border: 1px solid #1c2e56;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
    }}
    .panel-header-custom {{
        background-color: #101c3e;
        color: #00b4d8;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1.5px;
        padding: 8px 12px;
        border-radius: 6px;
        margin-bottom: 12px;
        border-left: 3px solid #ffb703;
        text-transform: uppercase;
    }}
    .risk-pill {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 800;
        font-size: 13px;
        text-align: center;
        letter-spacing: 0.5px;
    }}
    .risk-low {{ background-color: rgba(0, 230, 118, 0.15); color: #00e676; border: 1px solid #00e676; }}
    .risk-medium {{ background-color: rgba(255, 214, 0, 0.15); color: #ffd600; border: 1px solid #ffd600; }}
    .risk-high {{ background-color: rgba(255, 145, 0, 0.15); color: #ff9100; border: 1px solid #ff9100; }}
    .risk-critical {{ background-color: rgba(255, 23, 68, 0.2); color: #ff1744; border: 1px solid #ff1744; animation: blinker 1.5s linear infinite; }}
    
    @keyframes blinker {{
      50% {{ opacity: 0.5; }}
    }}
    </style>
    </head>
    <body>
    <div class="panel-card">
        <div class="panel-header-custom">OPERATOR STATUS</div>
        
        <!-- Semicircular SVG Gauge -->
        <div style="text-align: center; margin-top: 5px; margin-bottom: 12px;">
            <svg width="100%" height="90" viewBox="0 0 180 90" style="display: block; margin: auto;">
                <path d="M 20 85 A 70 70 0 0 1 160 85" fill="none" stroke="#1C2541" stroke-width="12" stroke-linecap="round"/>
                <path d="M 20 85 A 70 70 0 0 1 160 85" fill="none" stroke="{gauge_color}" stroke-width="12" stroke-linecap="round"
                      stroke-dasharray="220" stroke-dashoffset="{dashoffset}"/>
                <text x="90" y="60" text-anchor="middle" fill="#ffffff" font-size="28" font-weight="bold">{f_score}%</text>
                <text x="90" y="80" text-anchor="middle" fill="#8B9BB4" font-size="10" font-weight="500">Fatigue Score</text>
            </svg>
        </div>
        
        <!-- Risk Level -->
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #1c2e56; padding-bottom: 8px;">
            <span style="color:#8b9bb4; font-size:12px; font-weight: 600;">RISK LEVEL</span>
            <span class="risk-pill {risk_class}">{risk_text}</span>
        </div>
        
        <!-- PERCLOS Progress Bar -->
        <div style="margin-bottom: 12px;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="color:#8b9bb4; font-size:11px; font-weight: 500;">EYE CLOSURE (PERCLOS)</span>
                <span style="color:#ffffff; font-size:11px; font-weight:bold;">{perclos_perc}%</span>
            </div>
            <div style="background:#1c2541; height:8px; border-radius:4px; overflow:hidden;">
                <div style="background:linear-gradient(90deg, #ffd600, #ff9100); width:{perclos_perc}%; height:100%;"></div>
            </div>
        </div>
        
        <!-- Yawn detection text -->
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 12px;">
            <span style="color:#8b9bb4;">YAWN DETECTED</span>
            <span style="color:{yawn_detected_color}; font-weight:bold;">{yawn_detected_str}</span>
        </div>
        
        <!-- Head tilt status -->
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; font-size: 12px; border-bottom: 1px solid #1c2e56; padding-bottom: 8px;">
            <span style="color:#8b9bb4;">HEAD POSTURE</span>
            <span style="color:{posture_color}; font-weight:bold;">{posture}</span>
        </div>
        
        <!-- Shift timer clock -->
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 12px;">
            <span style="color:#8b9bb4;">SESSION TIME</span>
            <span style="color:#ffffff; font-weight:bold; font-family: monospace;">{session_time_str}</span>
        </div>
        
        <!-- System active running pill -->
        <div style="display: flex; justify-content: space-between; align-items: center; font-size: 12px; margin-top: 12px; border-top: 1px solid #1c2e56; padding-top: 10px;">
            <span style="color:#8b9bb4;">SYSTEM STATUS</span>
            <span style="color:#00e676; font-weight:bold; display: flex; align-items: center;">
                <span style="width:7px; height:7px; background-color:#00e676; border-radius:50%; display:inline-block; margin-right:6px; box-shadow: 0 0 5px #00e676;"></span>
                RUNNING
            </span>
        </div>
    </div>
    </body>
    </html>
    """
    return html

# Build dynamic Right Panel Alerts HTML (Contains its own CSS for Iframe isolation)
def build_right_panel(alert_level, voice_on_flag, beep_on_flag, recent_events_rows):
    # Determine alert title description
    if alert_level == "SAFE":
        alert_box_html = """
        <div style="background-color: rgba(0, 230, 118, 0.1); border: 1.5px solid #00e676; padding: 12px; border-radius: 6px; text-align: center; margin-bottom: 12px;">
            <div style="color: #00e676; font-weight: 800; font-size: 14px;">SAFE</div>
            <div style="color: #a0a0a0; font-size: 11px; margin-top: 2px;">Monitoring nominal. Operator focused.</div>
        </div>
        """
    elif alert_level == "WARNING":
        alert_box_html = """
        <div style="background-color: rgba(255, 145, 0, 0.15); border: 1.5px solid #ff9100; padding: 12px; border-radius: 6px; text-align: center; margin-bottom: 12px;">
            <div style="color: #ff9100; font-weight: 800; font-size: 14px;">🚨 WARNING</div>
            <div style="color: #ffffff; font-size: 11px; margin-top: 2px;">Drowsiness signs registered. Warning active.</div>
        </div>
        """
    else: # CRITICAL
        alert_box_html = """
        <div style="background-color: rgba(255, 23, 68, 0.2); border: 1.5px solid #ff1744; padding: 12px; border-radius: 6px; text-align: center; margin-bottom: 12px; animation: blinker 1.5s linear infinite;">
            <div style="color: #ff1744; font-weight: 800; font-size: 14px;">⚠️ CRITICAL</div>
            <div style="color: #ffffff; font-size: 11px; margin-top: 2px;">Continuous fatigue detected! Stop machine!</div>
        </div>
        """
        
    # Voice status tag class
    voice_label = "VOICE ALERT ON" if voice_on_flag else "VOICE ALERT OFF"
    voice_bg = "#ff1744" if voice_on_flag else "#1c2e56"
    voice_color = "#ffffff" if voice_on_flag else "#8b9bb4"
    
    # Beep status tag class
    beep_label = "BEEP ALERT ON" if beep_on_flag else "BEEP ALERT OFF"
    beep_bg = "#ffb703" if beep_on_flag else "#1c2e56"
    beep_color = "#000000" if beep_on_flag else "#8b9bb4"
    
    # Format Timeline list items
    timeline_items_html = ""
    if recent_events_rows:
        for row in recent_events_rows[:4]:
            ts = row[0]
            event_type = row[1]
            
            try:
                dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
                formatted_time = dt.strftime("%I:%M:%S %p")
            except Exception:
                formatted_time = ts
                
            if event_type == "EYE_CLOSURE":
                desc = "Eyes Closed (High)"
            elif event_type == "YAWN":
                desc = "Yawn Detected"
            elif event_type == "HEAD_TILT":
                desc = "Head Down"
            else:
                desc = f"Fatigue Threshold ({row[2]}%)"
                
            timeline_items_html += f"""
            <div class="timeline-item">
                <span class="timeline-dot"></span>
                <span class="timeline-time">{formatted_time}</span>
                <span class="timeline-desc">{desc}</span>
            </div>
            """
    else:
        timeline_items_html = "<div style='color:#8b9bb4; font-size:11px; text-align:center; padding:10px 0;'>No alarms logged yet</div>"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    body {{
        background-color: transparent;
        color: #ffffff;
        font-family: 'Inter', 'Outfit', sans-serif;
        margin: 0;
        padding: 0;
    }}
    .panel-card {{
        background: rgba(11, 20, 43, 0.85);
        border: 1px solid #1c2e56;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
    }}
    .panel-header-custom {{
        background-color: #101c3e;
        color: #00b4d8;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1.5px;
        padding: 8px 12px;
        border-radius: 6px;
        margin-bottom: 12px;
        border-left: 3px solid #ffb703;
        text-transform: uppercase;
    }}
    .timeline-item {{
        display: flex;
        align-items: center;
        margin-bottom: 8px;
        font-size: 11px;
    }}
    .timeline-dot {{
        width: 5px;
        height: 5px;
        background-color: #ff1744;
        border-radius: 50%;
        margin-right: 10px;
        box-shadow: 0 0 5px #ff1744;
    }}
    .timeline-time {{
        color: #ff4757;
        font-weight: 600;
        margin-right: 8px;
        width: 70px;
    }}
    .timeline-desc {{
        color: #e0e0e0;
    }}
    .db-status-card {{
        display: flex;
        align-items: center;
        gap: 12px;
        background: rgba(16, 28, 62, 0.4);
        border: 1px solid #1c2e56;
        border-radius: 8px;
        padding: 10px;
    }}
    @keyframes blinker {{
      50% {{ opacity: 0.5; }}
    }}
    </style>
    </head>
    <body>
    <div class="panel-card">
        <div class="panel-header-custom">ALERT LEVEL</div>
        
        {alert_box_html}
        
        <!-- Toggle button indicators -->
        <div style="background-color: {voice_bg}; color: {voice_color}; padding: 9px; border-radius: 6px; text-align:center; font-weight:bold; font-size:11px; margin-bottom:6px; display:flex; align-items:center; justify-content:center; gap:8px;">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
              <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/>
            </svg>
            {voice_label}
        </div>
        
        <div style="background-color: {beep_bg}; color: {beep_color}; padding: 9px; border-radius: 6px; text-align:center; font-weight:bold; font-size:11px; margin-bottom:15px; display:flex; align-items:center; justify-content:center; gap:8px;">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 22c1.1 0 2-.9 2-2h-4c0 1.1.89 2 2 2zm6-6v-5c0-3.07-1.64-5.64-4.5-6.32V4c0-.83-.67-1.5-1.5-1.5s-1.5.67-1.5 1.5v.68C7.63 5.36 6 7.92 6 11v5l-2 2v1h16v-1l-2-2z"/>
            </svg>
            {beep_label}
        </div>
        
        <!-- Timeline -->
        <div class="panel-header-custom" style="margin-top: 10px;">RECENT ALERTS</div>
        <div style="max-height: 100px; overflow-y: hidden;">
            {timeline_items_html}
        </div>
        
        <!-- Log saved locally card -->
        <div style="margin-top: 15px;" class="db-status-card">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="#00e676" style="flex-shrink: 0;">
              <path d="M12 2C6.48 2 2 4.02 2 6.5v11c0 2.48 4.48 4.5 10 4.5s10-2.02 10-4.5v-11C22 4.02 17.52 2 12 2zm0 14c-4.42 0-8-.9-8-2V12.1c1.35.85 4.48 1.4 8 1.4s6.65-.55 8-1.4V14c0 1.1-.9 2-8 2zm0-5c-4.42 0-8-.9-8-2V7.1c1.35.85 4.48 1.4 8 1.4s6.65-.55 8-1.4V9c0 1.1-.9 2-8 2zm0-6.5c-4.42 0-8-.9-8-2s3.58-2 8-2 8 .9 8 2-3.58 2-8 2z"/>
            </svg>
            <div style="font-size: 10px; line-height: 1.3;">
                <div style="font-weight: 700; color: #ffffff;">Offline Mode Active</div>
                <div style="color: #8b9bb4;">Logs saved locally to events.db</div>
            </div>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="#00e676" style="margin-left: auto; flex-shrink:0;">
              <path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/>
            </svg>
        </div>
    </div>
    </body>
    </html>
    """
    return html

# Build bottom 5 Monitoring Module Cards HTML (Contains its own CSS for Iframe isolation)
def build_bottom_modules(ear, mar, posture, fatigue):
    eye_status = "CLOSED" if ear < 0.22 else "ACTIVE"
    eye_color = "#ff1744" if eye_status == "CLOSED" else "#00e676"
    
    yawn_status = "YAWNING" if mar > 0.55 else "ACTIVE"
    yawn_color = "#ff9100" if yawn_status == "YAWNING" else "#00e676"
    
    pose_status = "DEVIATED" if posture != "Forward" else "ACTIVE"
    pose_color = "#ffd600" if pose_status == "DEVIATED" else "#00e676"
    
    posture_status = "ACTIVE"
    posture_color = "#00e676"
    
    scoring_status = "CRITICAL" if fatigue >= 65 else "WARNING" if fatigue >= 35 else "NOMINAL"
    scoring_color = "#ff1744" if scoring_status == "CRITICAL" else "#ffd600" if scoring_status == "WARNING" else "#00e676"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    body {{
        background-color: transparent;
        color: #ffffff;
        font-family: 'Inter', sans-serif;
        margin: 0;
        padding: 0;
        overflow: hidden;
    }}
    .modules-container {{
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 15px;
        margin-top: 10px;
    }}
    .bottom-module-box {{
        background: rgba(16, 28, 62, 0.7);
        border: 1px solid #1c2e56;
        border-radius: 8px;
        padding: 10px 5px;
        text-align: center;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }}
    .bottom-module-title {{
        font-size: 10px;
        color: #8b9bb4;
        text-transform: uppercase;
        font-weight: bold;
        letter-spacing: 0.8px;
        margin-top: 4px;
    }}
    .bottom-module-status {{
        font-size: 11px;
        font-weight: 800;
        margin-top: 2px;
    }}
    </style>
    </head>
    <body>
    <div class="modules-container">
        <div class="bottom-module-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="#00b4d8" style="display:block; margin:auto;">
              <path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>
            </svg>
            <div class="bottom-module-title">Eye Monitoring</div>
            <div class="bottom-module-status" style="color: {eye_color};">{eye_status}</div>
        </div>
        <div class="bottom-module-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="#00b4d8" style="display:block; margin:auto;">
              <path d="M9 11.75c-.69 0-1.25-.56-1.25-1.25s.56-1.25 1.25-1.25 1.25 0 1.25 1.25-.56 1.25-1.25 1.25zm6 0c-.69 0-1.25-.56-1.25-1.25s.56-1.25 1.25-1.25 1.25 0 1.25 1.25-.56 1.25-1.25 1.25zm-3 5.5c-1.66 0-3-1.34-3-3h6c0 1.66-1.34 3-3 3zm0-14.75c-5.52 0-10 4.48-10 10s4.48 10 10 10 10-4.48 10-10-4.48-10-10-10zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8z"/>
            </svg>
            <div class="bottom-module-title">Yawn Detection</div>
            <div class="bottom-module-status" style="color: {yawn_color};">{yawn_status}</div>
        </div>
        <div class="bottom-module-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="#00b4d8" style="display:block; margin:auto;">
              <path d="M12 2C6.48 2 2 6.48 2 12c0 3.86 2.18 7.2 5.4 8.88.54.28 1.15-.05 1.27-.66L9.6 15.6c.15-.72-.25-1.44-.92-1.72-1.3-.54-2.18-1.8-2.18-3.28 0-1.99 1.62-3.6 3.6-3.6s3.6 1.61 3.6 3.6c0 1.48-.88 2.74-2.18 3.28-.67.28-1.07 1-.92 1.72l.93 4.62c.12.61.73.94 1.27.66C19.82 19.2 22 15.86 22 12c0-5.52-4.48-10-10-10z"/>
            </svg>
            <div class="bottom-module-title">Head Pose Tracking</div>
            <div class="bottom-module-status" style="color: {pose_color};">{pose_status}</div>
        </div>
        <div class="bottom-module-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="#00b4d8" style="display:block; margin:auto;">
              <path d="M12 2c1.1 0 2 .9 2 2s-.9 2-2 2-2-.9-2-2 .9-2 2-2zm2 15.5H8.5V11c0-1.66 1.34-3 3-3H13v3h2.5c.83 0 1.5.67 1.5 1.5V16c0 .83-.67 1.5-1.5 1.5zM20 20H4v2h16v-2z"/>
            </svg>
            <div class="bottom-module-title">Posture Analysis</div>
            <div class="bottom-module-status" style="color: {posture_color};">{posture_status}</div>
        </div>
        <div class="bottom-module-box">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="#00b4d8" style="display:block; margin:auto;">
              <path d="M3.5 18.49l6-6.01 4 4L22 7.62l-1.41-1.41-7.09 7.09-4-4L3 15.68l.5 2.81z"/>
            </svg>
            <div class="bottom-module-title">Fatigue Scoring</div>
            <div class="bottom-module-status" style="color: {scoring_color};">{scoring_status}</div>
        </div>
    </div>
    </body>
    </html>
    """
    return html

# ----------------- MONITORED CORE LOOP -----------------

if run_system:
    recent_events = []
    try:
        recent_events = fetch_recent_events(5)
    except Exception:
        pass
        
    cap = None
    if not demo_mode:
        cap = get_camera(webcam_id)
        if not cap.isOpened():
            st.error("Failed to access camera. Switching to Simulator Mode.")
            demo_mode = True

    # Active Stream Processing
    while run_system:
        voice_flag = state.get("voice_enabled", True)
        beep_flag = state.get("beep_enabled", True)
        
        if demo_mode:
            frame = get_simulated_frame(state["fatigue_score"])
            
            # Simulate dynamic fatigue index oscillation
            state["frame_counter"] += 1
            if state["frame_counter"] % 12 == 0:
                state["fatigue_score"] = min(100, state["fatigue_score"] + 3)
            if state["frame_counter"] % 24 == 0:
                state["yawn_frames"] += 1
                
            ear = 0.28
            mar = 0.12
            if state["fatigue_score"] >= 65:
                status = "CRITICAL"
                alert = "EYE_CLOSURE"
                ear = 0.15
            elif state["fatigue_score"] >= 35:
                status = "WARNING"
                alert = "YAWN"
                mar = 0.65
            else:
                status = "SAFE"
                alert = None
                
            analysis = {
                "frame": frame.copy(),
                "landmarks": [],
                "fatigue_score": state["fatigue_score"],
                "eye_closed_frames": 0,
                "yawn_count": state["yawn_count"],
                "tilt_frames": 0,
                "head_posture": "Forward" if status == "SAFE" else "Tilted Down",
                "status": status,
                "alert": alert,
                "ear": ear,
                "mar": mar
            }
            
            # Overlay HUD on simulated copy frame
            h, w, _ = frame.shape
            cv2.rectangle(analysis["frame"], (15, 15), (90, 42), (18, 11, 8), -1)
            cv2.circle(analysis["frame"], (32, 28), 5, (0, 230, 118), -1)
            cv2.putText(analysis["frame"], "LIVE", (45, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.rectangle(analysis["frame"], (w - 105, 15), (w - 15, 42), (18, 11, 8), -1)
            cv2.putText(analysis["frame"], "FPS: 24", (w - 90, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            
            if status in ("WARNING", "CRITICAL"):
                bx1, by1, bx2, by2 = w - 280, 120, w - 20, 260
                overlay = analysis["frame"].copy()
                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (12, 12, 25), -1)
                cv2.addWeighted(overlay, 0.82, analysis["frame"], 0.18, 0, analysis["frame"])
                glow_color = (0, 0, 255) if status == "CRITICAL" else (0, 145, 255)
                cv2.rectangle(analysis["frame"], (bx1, by1), (bx2, by2), glow_color, 2)
                pts_tri = np.array([[bx1+30, by1+35], [bx1+12, by1+70], [bx1+48, by1+70]], np.int32)
                cv2.drawContours(analysis["frame"], [pts_tri], 0, glow_color, -1)
                cv2.putText(analysis["frame"], "!", (bx1+27, by1+63), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(analysis["frame"], "FATIGUE", (bx1+65, by1+45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, glow_color, 2)
                cv2.putText(analysis["frame"], "DETECTED", (bx1+65, by1+65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, glow_color, 2)
                cv2.putText(analysis["frame"], "Please take a break", (bx1+20, by1+105), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
                cv2.putText(analysis["frame"], "immediately!" if status == "CRITICAL" else "as soon as possible.", (bx1+20, by1+125), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
                
            bx1, by1, bx2, by2 = 30, h - 90, w - 30, h - 15
            overlay = analysis["frame"].copy()
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 15, 12), -1)
            cv2.addWeighted(overlay, 0.85, analysis["frame"], 0.15, 0, analysis["frame"])
            cv2.rectangle(analysis["frame"], (bx1, by1), (bx2, by2), (0, 180, 216), 1)
            cv2.rectangle(analysis["frame"], (bx1+15, by1+30), (bx1+25, by1+45), (0, 215, 255), -1)
            pts_spk = np.array([[bx1+25, by1+30], [bx1+35, by1+18], [bx1+35, by1+57], [bx1+25, by1+45]], np.int32)
            cv2.drawContours(analysis["frame"], [pts_spk], 0, (0, 215, 255), -1)
            cv2.ellipse(analysis["frame"], (bx1+38, by1+37), (5, 10), 0, -45, 45, (0, 215, 255), 1)
            voice_txt = "Simulated Feed: Nominal fatigue." if status == "SAFE" else "Voice Alert: Attention. Drowsy operator!"
            color_txt = (0, 230, 118) if status == "SAFE" else (0, 215, 255)
            cv2.putText(analysis["frame"], voice_txt, (bx1+60, by1+33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_txt, 1)
            cv2.putText(analysis["frame"], "Hardware check complete.", (bx1+60, by1+53), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 190, 200), 1)
            wave_x = bx2 - 160
            for i in range(13):
                wx = wave_x + i * 11
                amp = np.random.randint(6, 26) if status != "SAFE" else np.random.randint(2, 6)
                cv2.line(analysis["frame"], (wx, by1+37 - amp//2), (wx, by1+37 + amp//2), (0, 215, 255), 2)
            time.sleep(0.05)
            
        else:
            ret, frame = cap.read()
            if not ret:
                st.warning("No camera frame received from webcam ID. Switching to simulator.")
                demo_mode = True
                continue
            
            # Active tracking
            analysis = analyze_frame(frame, state, ear_thresh, yawn_thresh, tilt_thresh)

        # Extract details
        f_score = analysis["fatigue_score"]
        status = analysis["status"]
        alert = analysis["alert"]
        posture = analysis["head_posture"]
        ear_val = analysis["ear"]
        mar_val = analysis["mar"]
        
        # Save to DB and trigger audio alerts on transitions
        if alert and status != state.get("last_alert_level"):
            trigger_alert(status, f_score, voice_flag, beep_flag)
            try:
                log_event(alert, f_score, status, f"Operator Alert triggered: {alert}")
                recent_events = fetch_recent_events(5)
            except Exception:
                pass
            state["last_alert_level"] = status
            
        if status != state.get("last_status"):
            try:
                log_event(status, f_score, status, f"Status updated to {status}")
                recent_events = fetch_recent_events(5)
            except Exception:
                pass
            state["last_status"] = status
            
        # Log to Session history
        state["frame_counter"] += 1
        if state["frame_counter"] % 4 == 0:
            state["session_history"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "fatigue_score": f_score
            })
            if len(state["session_history"]) > 60:
                state["session_history"].pop(0)

        # Elapsed Session Timer
        elapsed = int(time.time() - state["start_time"])
        hr, rem = divmod(elapsed, 3600)
        mn, sc = divmod(rem, 60)
        session_time_str = f"{hr:02d}:{mn:02d}:{sc:02d}"

        # RENDER DYNAMIC COLUMNS (Using clean Isolated Iframes to hide transparent code syntax)
        with left_panel_placeholder.container():
            st.components.v1.html(
                build_left_panel(f_score, posture, ear_val, mar_val, session_time_str),
                height=410,
                scrolling=False
            )
            
        video_feed_placeholder.image(
            cv2.cvtColor(analysis["frame"], cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True
        )
        
        with right_panel_placeholder.container():
            st.components.v1.html(
                build_right_panel(status, voice_flag, beep_flag, recent_events),
                height=410,
                scrolling=False
            )
            
        with bottom_modules_placeholder.container():
            st.components.v1.html(
                build_bottom_modules(ear_val, mar_val, posture, f_score),
                height=110,
                scrolling=False
            )
            
        # RENDER PLOTLY CHARTS (With unique dynamic keys preventing Streamlit ID clashing)
        if state["frame_counter"] % 15 == 0:
            chart_key_suffix = f"{state['frame_counter'] // 15}"
            
            # A. Trend Line Plot
            if state["session_history"]:
                df = pd.DataFrame(state["session_history"])
                fig_trend = px.line(
                    df, x="time", y="fatigue_score", 
                    title="Real-Time Fatigue Index (0-100)",
                    labels={"time": "Time (HH:MM:SS)", "fatigue_score": "Fatigue Index Score"},
                    color_discrete_sequence=["#00b4d8"]
                )
                fig_trend.update_layout(
                    plot_bgcolor="rgba(16,28,62,0.4)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#ffffff",
                    margin=dict(l=20, r=20, t=40, b=20),
                    height=240,
                    xaxis_showgrid=False
                )
                trend_chart_placeholder.plotly_chart(
                    fig_trend, 
                    use_container_width=True, 
                    key=f"trend_line_chart_{chart_key_suffix}"
                )
                
            # B. Safety Rating Gauge
            safety_score = max(0, 100 - (state.get("yawn_count", 0) * 8) - (state.get("eye_closed_frames", 0) * 2))
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = safety_score,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Dynamic Operator Safety Rating", 'font': {'size': 14, 'color': '#ffffff'}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                    'bar': {'color': "#00e676" if safety_score >= 80 else "#ff9100" if safety_score >= 50 else "#ff1744"},
                    'bgcolor': "rgba(0,0,0,0)",
                    'borderwidth': 2,
                    'bordercolor': "#1c2e56",
                    'steps': [
                        {'range': [0, 50], 'color': 'rgba(255,23,68,0.1)'},
                        {'range': [50, 80], 'color': 'rgba(255,145,0,0.1)'},
                        {'range': [80, 100], 'color': 'rgba(0,230,118,0.1)'}
                    ]
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#ffffff",
                height=220,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            safety_score_placeholder.plotly_chart(
                fig_gauge, 
                use_container_width=True, 
                key=f"safety_gauge_chart_{chart_key_suffix}"
            )
            
            # C. Alert Frequency Bar
            try:
                raw_events = fetch_recent_events(100)
                if raw_events:
                    df_events = pd.DataFrame(raw_events, columns=["timestamp", "event_type", "score", "level", "details"])
                    df_alerts = df_events[df_events["event_type"].isin(["EYE_CLOSURE", "YAWN", "HEAD_TILT", "FATIGUE_THRESHOLD"])]
                    if not df_alerts.empty:
                        event_counts = df_alerts["event_type"].value_counts().reset_index()
                        event_counts.columns = ["Event Type", "Occurrences"]
                        fig_freq = px.bar(
                            event_counts, x="Event Type", y="Occurrences",
                            title="Logged Event Types Frequency",
                            color="Event Type",
                            color_discrete_sequence=["#ff1744", "#ff9100", "#ffd600", "#00b4d8"]
                        )
                        fig_freq.update_layout(
                            plot_bgcolor="rgba(16,28,62,0.4)",
                            paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#ffffff",
                            margin=dict(l=20, r=20, t=40, b=20),
                            height=240,
                            showlegend=False
                        )
                        freq_chart_placeholder.plotly_chart(
                            fig_freq, 
                            use_container_width=True, 
                            key=f"frequency_bar_chart_{chart_key_suffix}"
                        )
                    else:
                        freq_chart_placeholder.info("No alert events recorded in database yet.")
            except Exception:
                pass
                
            # D. Hourly Risk Analysis Bar
            try:
                raw_events = fetch_recent_events(100)
                if raw_events:
                    df_events = pd.DataFrame(raw_events, columns=["timestamp", "event_type", "score", "level", "details"])
                    df_events["Hour"] = df_events["timestamp"].apply(lambda t: t.split(" ")[1].split(":")[0] + ":00")
                    hour_counts = df_events["Hour"].value_counts().sort_index().reset_index()
                    hour_counts.columns = ["Hour of Day", "Event Count"]
                    
                    fig_hour = px.bar(
                        hour_counts, x="Hour of Day", y="Event Count",
                        title="Risk Analysis by Hour of Day",
                        color_discrete_sequence=["#ffb703"]
                    )
                    fig_hour.update_layout(
                        plot_bgcolor="rgba(16,28,62,0.4)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#ffffff",
                        margin=dict(l=20, r=20, t=40, b=20),
                        height=220
                    )
                    hourly_chart_placeholder.plotly_chart(
                        fig_hour, 
                        use_container_width=True, 
                        key=f"hourly_bar_chart_{chart_key_suffix}"
                    )
            except Exception:
                pass
                
            # Update event log table
            try:
                all_logs = fetch_recent_events(15)
                if all_logs:
                    logs_table_placeholder.table([{
                        "Timestamp": r[0],
                        "Event Type": r[1],
                        "Fatigue Score": f"{r[2]}%",
                        "Alert Level": r[3],
                        "Event Context": r[4]
                    } for r in all_logs])
                else:
                    logs_table_placeholder.info("Operator database event log table is empty.")
            except Exception:
                pass

        time.sleep(0.01)

else:
    # Standby Mode release camera
    if "cap" in state and state["cap"] is not None:
        try:
            state["cap"].release()
        except Exception:
            pass
        state["cap"] = None
        
    st.info("System Standby. Active monitoring is currently paused. Check 'Active Monitor Mode' to resume.")
