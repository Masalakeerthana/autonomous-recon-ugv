# Autonomous Reconnaissance & Hazard Detection UGV

A dual-use field robotics digital twin combining real-time computer vision (**YOLOv8**), pinhole monocular range estimation, and dynamic **A*** obstacle-avoidance path planning inside an interactive Command & Control (C2) interface.

## Overview & Real-World Applications
Unmanned Ground Vehicles (UGVs) operate in high-risk environments where human entry is hazardous or GPS signals are degraded:
- **Defense & Perimeter Reconnaissance:** Autonomous forward scouting, intrusion detection (personnel, vehicles, unattended packages), and dynamic route replanning around threat exclusion zones.
- **Disaster Search & Rescue (SAR):** Traversing rubble-strewn terrain to locate survivors and plot safe entry paths for rescue teams.
- **Critical Infrastructure Inspection:** Automated patrol of industrial facilities, refineries, and remote perimeters.

## System Architecture
1. **Optical Perception Engine (`perception_engine.py`):** Runs `YOLOv8n` object detection and estimates target distance (in meters) and horizontal bearing angle using pinhole camera geometry.
2. **Dynamic Path Planner (`path_planner.py`):** Computes shortest collision-free trajectories on a 2D occupancy grid using the **A* (A-Star)** algorithm with diagonal movement costs, automatically rerouting when new hazards appear.
3. **Edge Inference Benchmark (`benchmark_onnx.py`):** Exports the PyTorch model to **ONNX** format and evaluates frame latency and FPS on edge CPU hardware.
4. **Tactical C2 Dashboard (`app.py`):** Real-time **Streamlit** interface displaying annotated sensor feeds, a 2D occupancy/radar grid, planned A* waypoints, and live target telemetry logs.

## Edge CPU Performance Benchmark
Evaluated on **Intel Core Ultra 5 225H (CPU, 640x480 input resolution, 30-frame averaged runs)**:

| Runtime Backend | Precision / Format | Avg Latency (ms/frame) | Throughput (FPS) |
| :--- | :--- | :---: | :---: |
| **PyTorch** | FP32 (`.pt`) | **29.76 ms** | **33.6 FPS** |
| **ONNX Runtime** | FP32 (`.onnx`) | **34.08 ms** | **29.3 FPS** |

## Installation & Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Masalakeerthana/autonomous-recon-ugv.git
   cd autonomous-recon-ugv
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate
   pip install -r requirements.txt
   ```

3. **Launch the Tactical C2 Dashboard**
   ```bash
   streamlit run app.py
   ```

4. **Run the PyTorch vs. ONNX CPU Benchmark**
   ```bash
   python benchmark_onnx.py
   ```

## Future Roadmap
- **ROS2 + Gazebo 3D Physics Twin:** Porting the perception and A* planning nodes to ROS2 Humble with Nav2 and 2D LiDAR SLAM.
- **Sensor Fusion:** Integrating monocular depth networks (MiDaS / Depth Anything) with 2D LiDAR scans for unstructured terrain mapping.
