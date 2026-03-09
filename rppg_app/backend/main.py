import os
import cv2
import numpy as np
import time

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from rppg_app.backend.face_detector import FaceDetector
from rppg_app.backend.rppg_signal import RPPGSignal
from rppg_app.backend.heart_rate import HeartRateEstimator
from rppg_app.backend.signal_quality import SignalQuality


app = FastAPI()

# Enable CORS for easier frontend development 
# This allows you to run the frontend on a different port (like Live Server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- CONFIG ----------------
FPS = 25
TARGET_WIDTH = 640
JPEG_QUALITY = 70
DETECT_EVERY_N = 5 # Boost FPS by tracking only 20% of the time
WINDOW_SIZE = 300 # 12-second window (at 25 FPS) for medical-grade stability
MIN_SIGNAL_LEN = 60
SESSION_DURATION = 60
MAX_SIGNAL_LEN = 600

# VIDEO_SOURCE = "c:\\Users\\20fe1\\Downloads\\6332722-hd_2048_1080_25fps.mp4"
VIDEO_SOURCE = 0  # use webcam instead
# ----------------------------------------


detector = FaceDetector()
MAX_SIGNAL_LEN = 600
rppg = RPPGSignal(buffer_size=MAX_SIGNAL_LEN)
hr_estimator = HeartRateEstimator(fps=FPS)
quality_checker = SignalQuality()

current_metrics = {
    "bpm": 0,
    "confidence": 0,
    "status": "Initializing",
    "elapsed_secs": 0,
    "average_bpm": 0,
    "waveform": [],     # Filtered
    "raw_waveform": []  # Raw comparison
}

def get_video_fps(cap):
    v_fps = cap.get(cv2.CAP_PROP_FPS)
    # Basic fallback mostly for webcams if 0 is returned
    if v_fps is None or v_fps <= 0 or v_fps > 120:
        return 30.0
    return v_fps


def generate_frames():

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    
    # Detect actual video FPS
    video_fps = get_video_fps(cap)
    print(f"DEBUG: Video FPS detected as {video_fps}")
    
    # Update components with correct FPS
    hr_estimator.fps = video_fps

    frame_count = 0
    hr_history = []

    session_start = time.time()

    cached_landmarks = None

    frame_delay = 1.0 / video_fps

    try:
        while True:

            start_loop = time.time()

            success, frame = cap.read()

            if not success:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # -------- resize early (performance) --------
            h, w = frame.shape[:2]
            scale = TARGET_WIDTH / w
            new_h = int(h * scale)
            frame = cv2.resize(frame, (TARGET_WIDTH, new_h))
            # --------------------------------------------

            frame_count += 1

            # 1. Periodic Face/ROI Tracking (Heavy)
            if frame_count % DETECT_EVERY_N == 0 or cached_landmarks is None:
                _, landmarks = detector.detect_face_and_rois(frame)
                if landmarks is not None:
                    cached_landmarks = landmarks

            # 2. Every-frame Signal Extraction (Light)
            if cached_landmarks is not None:
                
                # Crop ROIs based on cached coordinates
                current_rois = {}
                for name, pts in cached_landmarks.items():
                    if name == "face": continue
                    p1, p2 = pts
                    # Clamp to frame boundaries
                    y1, y2 = max(0, p1[1]), min(new_h, p2[1])
                    x1, x2 = max(0, p1[0]), min(TARGET_WIDTH, p2[0])
                    current_rois[name] = frame[y1:y2, x1:x2]

                # extract & fuse
                rppg.extract_rgb_signal(current_rois)
                signal = rppg.get_pos_signal()
                
                # Use dynamic FPS for live webcam to prevent skewed BPM, 
                # but rely on video metadata for pre-recorded files
                if isinstance(VIDEO_SOURCE, int) or str(VIDEO_SOURCE).isdigit():
                    dyn_fps = rppg.get_actual_fps()
                    if dyn_fps is not None and dyn_fps > 0:
                        hr_estimator.fps = dyn_fps
                else:
                    hr_estimator.fps = video_fps 

                if len(signal) > MIN_SIGNAL_LEN:

                    signal_window = signal[-WINDOW_SIZE:]

                    bpm = hr_estimator.estimate_hr(signal_window)
                    conf = quality_checker.compute_snr(signal_window, hr_estimator.fps, bpm)

                    # HR smoothing & Stability Logic
                    # Lowered thresholds for better visibility in compressed videos
                    if 40 < bpm < 180 and conf > 0.35:
                        # Harmonic check: If new BPM is ~2x or ~0.5x of current stable BPM, ignore it
                        prev_bpm = current_metrics["bpm"]
                        if prev_bpm > 0:
                            ratio = bpm / prev_bpm
                            if (0.45 < ratio < 0.55) or (1.9 < ratio < 2.1):
                                conf *= 0.5 # Penalize confidence
                        
                        if conf > 0.35:
                            hr_history.append(bpm)

                    if conf > 0.35:
                        current_metrics["status"] = "Measuring"
                    elif conf > 0.15:
                        current_metrics["status"] = "Signal Weak"
                    else:
                        current_metrics["status"] = "Unstable"

                    # Apply smoothing if we have history, otherwise use raw instant reading
                    if len(hr_history) > 3:
                        # Use a 7-reading moving average for much higher stability (like a smartwatch)
                        stable_bpm = np.mean(hr_history[-7:])
                        current_metrics["bpm"] = int(stable_bpm)
                    else:
                        # Only fall back to instant reading if we literally just started
                        if conf > 0.15:
                            current_metrics["bpm"] = int(bpm)
                    
                    current_metrics["confidence"] = round(conf, 2)
                    
                    # Normalize waveforms - ALWAYS update for live feedback
                    wave_slice = signal[-150:]
                    raw_signal = rppg.get_pos_signal(use_raw=True)
                    raw_slice = raw_signal[-150:] if len(raw_signal) >= 150 else raw_signal
                    
                    # Filtered (Normalized -1 to 1)
                    sig_min, sig_max = np.min(wave_slice), np.max(wave_slice)
                    if sig_max > sig_min:
                        current_metrics["waveform"] = (2 * (wave_slice - sig_min) / (sig_max - sig_min) - 1).tolist()
                    
                    # Raw (Normalized -1 to 1, but keep separate for chart)
                    raw_min, raw_max = np.min(raw_slice), np.max(raw_slice)
                    if raw_max > raw_min:
                        current_metrics["raw_waveform"] = (2 * (raw_slice - raw_min) / (raw_max - raw_min) - 1).tolist()

            else:
                current_metrics["status"] = "No face detected"
                current_metrics["waveform"] = []

            # -------- session metrics --------

            elapsed = time.time() - session_start

            current_metrics["elapsed_secs"] = int(elapsed)

            if len(hr_history) > 0:
                current_metrics["average_bpm"] = int(np.mean(hr_history))

            # Get values for overlay
            bpm_val = current_metrics["bpm"]
            conf_val = current_metrics["confidence"]

            # -------- minimalist medical overlay --------
            # Match "Lab Test" aesthetics: No big block, just floating markers
            
            if cached_landmarks is not None:
                (fx1, fy1), (fx2, fy2) = cached_landmarks["face"]
                # 1. Face Bounding Box - Corner Brackets (White, thin)
                l_face = 30 # Length of brackets
                # Top-left
                cv2.line(frame, (fx1, fy1), (fx1 + l_face, fy1), (255, 255, 255), 1)
                cv2.line(frame, (fx1, fy1), (fx1, fy1 + l_face), (255, 255, 255), 1)
                # Top-right
                cv2.line(frame, (fx2, fy1), (fx2 - l_face, fy1), (255, 255, 255), 1)
                cv2.line(frame, (fx2, fy1), (fx2, fy1 + l_face), (255, 255, 255), 1)
                # Bottom-left
                cv2.line(frame, (fx1, fy2), (fx1 + l_face, fy2), (255, 255, 255), 1)
                cv2.line(frame, (fx1, fy2), (fx1, fy2 - l_face), (255, 255, 255), 1)
                # Bottom-right
                cv2.line(frame, (fx2, fy2), (fx2 - l_face, fy2), (255, 255, 255), 1)
                cv2.line(frame, (fx2, fy2), (fx2, fy2 - l_face), (255, 255, 255), 1)
                
                # 2. ROI Box - Corner Brackets (Bright Cyan, thicker)
                cyan = (255, 255, 0) # BGR
                l_roi = 10 # Length of ROI brackets
                
                for roi_name in ["forehead", "left_cheek", "right_cheek"]:
                    (rx1, ry1), (rx2, ry2) = cached_landmarks[roi_name]
                    
                    # Top-left
                    cv2.line(frame, (rx1, ry1), (rx1 + l_roi, ry1), cyan, 2)
                    cv2.line(frame, (rx1, ry1), (rx1, ry1 + l_roi), cyan, 2)
                    # Top-right
                    cv2.line(frame, (rx2, ry1), (rx2 - l_roi, ry1), cyan, 2)
                    cv2.line(frame, (rx2, ry1), (rx2, ry1 + l_roi), cyan, 2)
                    # Bottom-left
                    cv2.line(frame, (rx1, ry2), (rx1 + l_roi, ry2), cyan, 2)
                    cv2.line(frame, (rx1, ry2), (rx1, ry2 - l_roi), cyan, 2)
                    # Bottom-right
                    cv2.line(frame, (rx2, ry2), (rx2 - l_roi, ry2), cyan, 2)
                    cv2.line(frame, (rx2, ry2), (rx2, ry2 - l_roi), cyan, 2)
                    
                    # Draw bright processing dot
                    cx = (rx1 + rx2) // 2
                    cy = (ry1 + ry2) // 2
                    cv2.circle(frame, (cx, cy), 2, cyan, -1)

                # 3. Heart Rate Banner (Match reference video green box)
                if current_metrics["bpm"] > 0:
                    hr_text = f"HR: {current_metrics['bpm']} BPM"
                    font = cv2.FONT_HERSHEY_DUPLEX
                    scale = 0.5
                    thickness = 1
                    (tw, th), baseline = cv2.getTextSize(hr_text, font, scale, thickness)
                    
                    # Banner Background (Bright Green)
                    cv2.rectangle(frame, (fx1, fy2 - th - 10), (fx1 + tw + 10, fy2), (0, 255, 0), -1)
                    # Text (Match video style)
                    cv2.putText(frame, hr_text, (fx1 + 5, fy2 - 5), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

            # Bottom Status Bar (Very subtle)
            status_str = current_metrics["status"]
            status_color = (0, 255, 0) if conf_val > 0.4 else (0, 165, 255)
            cv2.putText(frame, f"v1.2-PRECISION | FPS: {int(hr_estimator.fps)} | Stat: {status_str} | Conf: {int(conf_val*100)}%", 
                        (10, new_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)


            # -------- encode frame --------

            ret, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            frame_bytes = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame_bytes +
                b'\r\n'
            )

            # -------- Maintain original video flow --------
            # No extra sleep - rely on the yield/StreamingResponse flow
    finally:
        cap.release()
        print("DEBUG: Video capture released.")


@app.get("/video_feed")
async def video_feed():

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/telemetry")
async def telemetry(response: Response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return current_metrics


# -------- serve frontend --------

try:

    frontend_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "frontend"
    )

    app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")

except Exception as e:

    print("Frontend mount failed:", e)


@app.get("/")
async def index():

    return HTMLResponse(
        "<h1>rPPG Backend Running</h1>"
        "<p>Open <a href='/frontend/index.html'>Frontend</a></p>"
    )