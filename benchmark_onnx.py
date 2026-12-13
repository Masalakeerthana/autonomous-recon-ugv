import time
import numpy as np
from ultralytics import YOLO

def run_benchmark():
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # 1. Standard PyTorch CPU Benchmark
    pt_model = YOLO("yolov8n.pt")
    for _ in range(5):
        pt_model(dummy_frame, verbose=False)

    t0 = time.perf_counter()
    for _ in range(30):
        pt_model(dummy_frame, verbose=False)
    pt_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0

    # 2. Export to ONNX & Benchmark ONNX Runtime
    onnx_path = pt_model.export(format="onnx", imgsz=640, simplify=True)
    onnx_model = YOLO(onnx_path, task="detect")
    for _ in range(5):
        onnx_model(dummy_frame, verbose=False)

    t1 = time.perf_counter()
    for _ in range(30):
        onnx_model(dummy_frame, verbose=False)
    onnx_ms = ((time.perf_counter() - t1) / 30.0) * 1000.0

    print("\n--- UGV Edge Perception CPU Benchmark (640x480) ---")
    print(f"PyTorch (FP32)      : {pt_ms:.2f} ms/frame ({1000.0/pt_ms:.1f} FPS)")
    print(f"ONNX Runtime (CPU)  : {onnx_ms:.2f} ms/frame ({1000.0/onnx_ms:.1f} FPS)")

if __name__ == "__main__":
    run_benchmark()
