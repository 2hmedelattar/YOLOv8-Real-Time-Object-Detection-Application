"""
CLI runner — Car Detection without web dashboard
Shows live window with OpenCV
"""

import cv2
import argparse
import time
from detector import CarDetector, shared_state, state_lock


def main():
    parser = argparse.ArgumentParser(description="Car Detection CLI")
    parser.add_argument("--source", default=0, help="Camera index or video file path")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (0-1)")
    parser.add_argument("--headless", action="store_true", help="No display window (log only)")
    args = parser.parse_args()

    # Convert source to int if it's a digit
    try:
        args.source = int(args.source)
    except ValueError:
        pass

    detector = CarDetector(source=args.source, confidence=args.conf)

    if not detector.load_model():
        print("❌ Failed to load model. Install: pip install ultralytics")
        return

    import cv2
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"❌ Cannot open source: {args.source}")
        return

    print("▶ Detection started. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(args.source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("⚠ Frame grab failed, retrying...")
                    time.sleep(0.1)
                    continue

            frame, boxes, count = detector.detect_frame(frame)

            # Simple HUD
            cv2.rectangle(frame, (0,0), (300, 70), (0,0,0), -1)
            cv2.putText(frame, f"Cars now: {count}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,100), 2)
            cv2.putText(frame, f"Today total: {shared_state['total_today']}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,200,255), 2)

            if not args.headless:
                cv2.imshow("Car Detection (Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        print(f"\n📊 Total vehicles detected today: {shared_state['total_today']}")


if __name__ == "__main__":
    main()
