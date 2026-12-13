import cv2
import numpy as np
from ultralytics import YOLO

# Real-world reference heights (meters) for pinhole distance estimation
KNOWN_HEIGHTS = {
    "person": 1.70,
    "car": 1.50,
    "truck": 3.00,
    "motorcycle": 1.20,
    "backpack": 0.50,
    "suitcase": 0.65,
}

THREAT_CLASSES = set(KNOWN_HEIGHTS.keys())

class UGVPerceptionEngine:
    def __init__(self, model_path="yolov8n.pt", focal_length_px=650.0):
        self.model = YOLO(model_path)
        self.focal_length = focal_length_px

    def estimate_distance(self, label, box_height_px):
        if box_height_px <= 0 or label not in KNOWN_HEIGHTS:
            return None
        return round((KNOWN_HEIGHTS[label] * self.focal_length) / box_height_px, 2)

    def analyze_frame(self, frame, conf_threshold=0.45):
        results = self.model(frame, verbose=False)[0]
        annotated = frame.copy()
        detections = []
        img_h, img_w = frame.shape[:2]

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            if label not in THREAT_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_h = y2 - y1
            center_x = (x1 + x2) / 2.0

            distance_m = self.estimate_distance(label, box_h)
            # Horizontal bearing angle (-30 deg left to +30 deg right)
            bearing_deg = round(((center_x - img_w / 2.0) / (img_w / 2.0)) * 30.0, 1)

            color = (0, 0, 255) if label in {"person", "backpack", "suitcase"} else (0, 165, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            tag = f"{label.upper()} {conf:.2f} | {distance_m}m ({bearing_deg} deg)"
            cv2.putText(annotated, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            detections.append({
                "target": label,
                "confidence": round(conf, 2),
                "distance_m": distance_m,
                "bearing_deg": bearing_deg,
            })

        return annotated, detections
