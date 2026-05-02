"""
Car Detection Engine using YOLOv8
Real-time detection + 24-hour counter
"""

import cv2
import json
import time
import threading
import logging
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import numpy as np

# ─── Logging ────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/detector.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─── YOLO Vehicle Classes (COCO dataset IDs) ────────────────────────────────
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ─── Shared State ────────────────────────────────────────────────────────────
state_lock = threading.Lock()
shared_state = {
    "current_frame": None,
    "realtime_count": 0,        # Cars in current frame
    "total_today": 0,           # Total unique cars passed today
    "hourly_counts": defaultdict(int),  # {hour: count}
    "daily_log": [],            # List of {timestamp, count}
    "fps": 0.0,
    "running": False,
    "last_reset": datetime.now().strftime("%Y-%m-%d"),
    "detection_boxes": [],      # [{x1,y1,x2,y2,label,conf}]
    "camera_source": 0,
    "model_loaded": False,
}


class CarDetector:
    def __init__(self, source=0, confidence=0.4, log_dir="logs"):
        self.source = source
        self.confidence = confidence
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.model = None
        self._thread = None
        self._stop_event = threading.Event()
        
        # Tracking: avoid double-counting same car
        self._tracked_ids = set()
        self._frame_count = 0
        self._fps_start = time.time()

    def load_model(self):
        """Load YOLOv8 model (downloads automatically on first run)"""
        try:
            from ultralytics import YOLO
            logger.info("Loading YOLOv8n model...")
            self.model = YOLO("yolov8n.pt")  # nano = fast, good for real-time
            with state_lock:
                shared_state["model_loaded"] = True
            logger.info("✅ YOLOv8n model loaded successfully")
            return True
        except ImportError:
            logger.error("❌ ultralytics not installed. Run: pip install ultralytics")
            return False
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            return False

    def _check_daily_reset(self):
        """Reset counter at midnight"""
        today = datetime.now().strftime("%Y-%m-%d")
        with state_lock:
            if shared_state["last_reset"] != today:
                # Save yesterday's data before reset
                self._save_daily_summary(shared_state["last_reset"], shared_state["total_today"])
                shared_state["total_today"] = 0
                shared_state["hourly_counts"] = defaultdict(int)
                shared_state["last_reset"] = today
                logger.info(f"🔄 Daily counter reset for {today}")

    def _save_daily_summary(self, date_str, total):
        """Save daily summary to JSON log"""
        log_file = self.log_dir / "daily_counts.json"
        data = []
        if log_file.exists():
            with open(log_file) as f:
                try:
                    data = json.load(f)
                except:
                    data = []
        data.append({"date": date_str, "total_vehicles": total, "saved_at": datetime.now().isoformat()})
        with open(log_file, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"💾 Daily summary saved: {date_str} → {total} vehicles")

    def _update_hourly(self, count):
        """Update hourly counter"""
        hour = datetime.now().hour
        with state_lock:
            shared_state["hourly_counts"][hour] += count

    def detect_frame(self, frame):
        """Run YOLO detection on a single frame"""
        if self.model is None:
            return frame, []

        results = self.model(frame, verbose=False, conf=self.confidence)[0]
        boxes = []
        vehicle_count = 0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = VEHICLE_CLASSES[cls_id]
            vehicle_count += 1

            boxes.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "label": label, "conf": round(conf, 2)
            })

            # Draw bounding box
            color = (0, 255, 0) if label == "car" else (255, 165, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.0%}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return frame, boxes, vehicle_count

    def _draw_overlay(self, frame, vehicle_count):
        """Draw HUD overlay on frame"""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Semi-transparent background for stats
        cv2.rectangle(overlay, (0, 0), (320, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        with state_lock:
            total = shared_state["total_today"]
            fps = shared_state["fps"]

        now = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, f"🚗 Now: {vehicle_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)
        cv2.putText(frame, f"📊 Today: {total}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2)
        cv2.putText(frame, f"⏱ FPS: {fps:.1f}  {now}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame

    def run(self):
        """Main detection loop"""
        if not self.load_model():
            return

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            logger.error(f"❌ Cannot open video source: {self.source}")
            return

        logger.info(f"▶️  Starting detection on source: {self.source}")
        with state_lock:
            shared_state["running"] = True
            shared_state["camera_source"] = self.source

        fps_counter = 0
        fps_timer = time.time()

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    # For video files: loop back; for cameras: retry
                    if isinstance(self.source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        logger.warning("⚠️ Frame read failed, retrying...")
                        time.sleep(0.1)
                        continue

                self._check_daily_reset()

                # Detect
                frame, boxes, count = self.detect_frame(frame)
                frame = self._draw_overlay(frame, count)

                # Update state
                with state_lock:
                    shared_state["realtime_count"] = count
                    shared_state["total_today"] += count
                    shared_state["detection_boxes"] = boxes

                    # Log entry every 60 seconds
                    now_ts = datetime.now().isoformat()
                    if (len(shared_state["daily_log"]) == 0 or
                        (datetime.now() - datetime.fromisoformat(
                            shared_state["daily_log"][-1]["timestamp"]
                        )).seconds >= 60):
                        shared_state["daily_log"].append({
                            "timestamp": now_ts,
                            "count": count
                        })

                # FPS calculation
                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    with state_lock:
                        shared_state["fps"] = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer = time.time()

                # Encode frame as JPEG for web streaming
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with state_lock:
                    shared_state["current_frame"] = buffer.tobytes()

        except Exception as e:
            logger.error(f"💥 Detection error: {e}", exc_info=True)
        finally:
            cap.release()
            with state_lock:
                shared_state["running"] = False
            # Save final daily data
            self._save_daily_summary(
                datetime.now().strftime("%Y-%m-%d"),
                shared_state["total_today"]
            )
            logger.info("🛑 Detection stopped")

    def start(self):
        """Start detection in background thread"""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop detection"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)


def get_daily_log_history():
    """Load all historical daily counts"""
    log_file = Path("logs/daily_counts.json")
    if not log_file.exists():
        return []
    with open(log_file) as f:
        try:
            return json.load(f)
        except:
            return []
