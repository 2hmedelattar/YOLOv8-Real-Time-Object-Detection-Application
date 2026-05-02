"""
Flask Web Server — Car Detection Dashboard
Real-time video stream + stats API
"""

import json
import time
import threading
from datetime import datetime
from collections import defaultdict
from flask import Flask, Response, render_template, jsonify, request
from detector import CarDetector, shared_state, state_lock, get_daily_log_history

app = Flask(__name__)

# Global detector instance
detector = None


# ─── Video Stream ─────────────────────────────────────────────────────────────
def generate_frames():
    """MJPEG frame generator for live video feed"""
    while True:
        with state_lock:
            frame = shared_state.get("current_frame")
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        time.sleep(0.033)  # ~30 FPS max


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ─── API Endpoints ────────────────────────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    """Current real-time stats"""
    with state_lock:
        hourly = dict(shared_state["hourly_counts"])
        return jsonify({
            "realtime_count": shared_state["realtime_count"],
            "total_today": shared_state["total_today"],
            "fps": round(shared_state["fps"], 1),
            "running": shared_state["running"],
            "model_loaded": shared_state["model_loaded"],
            "last_reset": shared_state["last_reset"],
            "hourly_counts": hourly,
            "timestamp": datetime.now().isoformat(),
        })


@app.route("/api/history")
def api_history():
    """Historical daily counts"""
    return jsonify(get_daily_log_history())


@app.route("/api/hourly")
def api_hourly():
    """Hourly breakdown for today"""
    with state_lock:
        hourly = dict(shared_state["hourly_counts"])
    # Fill missing hours with 0
    full = {str(h): hourly.get(h, 0) for h in range(24)}
    return jsonify(full)


@app.route("/api/start", methods=["POST"])
def api_start():
    """Start/restart detection"""
    global detector
    data = request.get_json(silent=True) or {}
    source = data.get("source", 0)
    conf = float(data.get("confidence", 0.4))

    if detector:
        detector.stop()

    # Convert to int if it's a camera index string
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass  # Keep as string path

    detector = CarDetector(source=source, confidence=conf)
    detector.start()
    return jsonify({"status": "started", "source": source})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop detection"""
    global detector
    if detector:
        detector.stop()
    return jsonify({"status": "stopped"})


# ─── Main Dashboard ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("dashboard.html")


if __name__ == "__main__":
    print("=" * 60)
    print("  🚗 Car Detection Dashboard")
    print("  Open: http://localhost:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    
import requests

SUPABASE_URL = "https://xyannitimdaxoqjztedj.supabase.co/rest/v1/Traffic_Data?street_name=eq.Main%20Street"
SUPABASE_KEY = "sb_publishable__KbJL5RmXlQ8EtWGyGoUmw_c_rt6n8R"

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=minimal"
}

def update_cars_in_db(car_count):
    data = {
        "cars_count": car_count
    }
    try:
        response = requests.patch(SUPABASE_URL, headers=HEADERS, json=data)
        if response.status_code in [200, 204]:
            print("Success: ", car_count)
        else:
            print("Error: ", response.text)
    except Exception as e:
        print("Exception: ", e)