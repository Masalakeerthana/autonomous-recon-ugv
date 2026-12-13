import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from path_planner import AStarPlanner
from perception_engine import UGVPerceptionEngine

st.set_page_config(page_title="Autonomous Recon UGV - C2", layout="wide")
st.title("🛡️ Autonomous Reconnaissance & Hazard Detection UGV")
st.caption("Dual-Use Field Robotics Digital Twin: Real-Time YOLOv8 Perception + Pinhole Range Estimation + Dynamic A* Navigation")

@st.cache_resource
def load_engine():
    return UGVPerceptionEngine("yolov8n.pt")

engine = load_engine()
planner = AStarPlanner(grid_size=20)

st.sidebar.header("Mission Parameters")
mission_mode = st.sidebar.selectbox("Operational Mode", ["Defense Perimeter Recon", "Disaster Search & Rescue"])
conf_thresh = st.sidebar.slider("Detection Confidence Threshold", 0.25, 0.85, 0.45, 0.05)
inject_hazard = st.sidebar.checkbox("Simulate Dynamic Hazard on Route", value=True)

col1, col2 = st.columns([1.15, 1])

with col1:
    st.subheader("1. UGV Optical Sensor Feed")
    source = st.radio("Select Sensor Input", ["Synthetic Patrol Frame (Demo)", "Upload Image / Patrol Frame", "Live Laptop Webcam"], horizontal=True)

    frame = None
    if source == "Synthetic Patrol Frame (Demo)":
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (35, 45, 40)
        cv2.putText(frame, f"UGV OPTICAL SENSOR - {mission_mode.upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
        cv2.putText(frame, "Upload a street/field image or switch to Webcam for live YOLO detection", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    elif source == "Upload Image / Patrol Frame":
        uploaded = st.file_uploader("Upload field/street image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif source == "Live Laptop Webcam":
        cam_img = st.camera_input("Capture UGV Sensor Frame")
        if cam_img:
            file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    detections = []
    if frame is not None:
        annotated, detections = engine.analyze_frame(frame, conf_threshold=conf_thresh)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width='stretch')

with col2:
    st.subheader("2. Tactical 2D Occupancy Grid & A* Route")
    grid = np.zeros((20, 20), dtype=int)
    # Static terrain obstacles (buildings, rubble, barriers)
    grid[4:9, 6] = 1
    grid[11:16, 12] = 1
    grid[7, 13:17] = 1

    start = (18, 2)
    goal = (2, 17)

    # Map detected targets or simulated hazards onto tactical grid
    if inject_hazard or len(detections) > 0:
        grid[9:11, 8:10] = 2  # Dynamic threat/hazard exclusion zone

    for idx, det in enumerate(detections[:4]):
        dist_cells = min(16, max(2, int((det["distance_m"] or 5.0))))
        bearing_offset = int((det["bearing_deg"] / 30.0) * 6)
        r = max(1, min(18, start[0] - dist_cells))
        c = max(1, min(18, start[1] + 5 + bearing_offset))
        grid[r, c] = 2

    path = planner.plan(grid, start, goal)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    cmap = plt.cm.colors.ListedColormap(["#1e293b", "#64748b", "#ef4444"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2)

    if path:
        py, px = zip(*path)
        ax.plot(px, py, color="#38bdf8", linewidth=2.5, marker="o", markersize=3, label="A* Safe Path")

    ax.scatter(start[1], start[0], color="#22c55e", s=120, label="UGV Start", zorder=5)
    ax.scatter(goal[1], goal[0], color="#facc15", s=120, marker="*", label="Recon Waypoint", zorder=5)
    ax.set_xticks(range(0, 20, 2))
    ax.set_yticks(range(0, 20, 2))
    ax.grid(color="#334155", linestyle="--", linewidth=0.5)
    ax.legend(loc="lower right", fontsize=8)
    st.pyplot(fig)

st.subheader("3. Real-Time Telemetry & Target Log")
if detections:
    st.dataframe(detections, width='stretch')
else:
    st.info("No targets detected in current frame. Upload an image with people/vehicles/backpacks or use Live Laptop Webcam to test real-time ranging.")
