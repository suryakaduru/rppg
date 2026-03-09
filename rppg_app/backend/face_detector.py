import cv2
import mediapipe as mp
import numpy as np
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceDetector:
    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def detect_face_and_rois(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.detector.detect(mp_image)

        if not results.face_landmarks:
            return None, None

        landmarks = results.face_landmarks[0]
        pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks])

        # ---------- ROI selection ----------
        
        # Face box (overall size used for relative ROI scaling)
        face_x, face_y, face_w, face_h = cv2.boundingRect(pts)

        # ---------- Exact Landmark-Based ROI selection ----------
        # Instead of guessing percentages which vary by face shape, 
        # use exact, anatomically consistent points.
        
        # Helper to get pixel coordinates from landmark index
        def get_pt(idx):
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)
            
        roi_size = int(face_w * 0.12) # Size of the box based on face width
        half_size = roi_size // 2

        # 1. Forehead ROI (Center of forehead, landmark 10)
        fx, fy = get_pt(10)
        fh_x1, fh_y1 = fx - int(half_size * 1.5), fy - half_size
        fh_x2, fh_y2 = fx + int(half_size * 1.5), fy + half_size 

        # 2. Left Cheek ROI (Lower cheek to avoid glasses, landmark 205)
        # Note: 'Left' on screen means right on face for a webcam unless flipped
        lcx, lcy = get_pt(205)
        lc_x1, lc_y1 = lcx - half_size, lcy - half_size
        lc_x2, lc_y2 = lcx + half_size, lcy + half_size

        # 3. Right Cheek ROI (Lower right cheek, landmark 425)
        rcx, rcy = get_pt(425)
        rc_x1, rc_y1 = rcx - half_size, rcy - half_size
        rc_x2, rc_y2 = rcx + half_size, rcy + half_size

        # Return dict matching main.py structure (points instead of w, h)
        landmarks_dict = {
            "face": [(face_x, face_y), (face_x+face_w, face_y+face_h)],
            "forehead": [(max(0, fh_x1), max(0, fh_y1)), (min(w, fh_x2), min(h, fh_y2))],
            "left_cheek": [(max(0, lc_x1), max(0, lc_y1)), (min(w, lc_x2), min(h, lc_y2))],
            "right_cheek": [(max(0, rc_x1), max(0, rc_y1)), (min(w, rc_x2), min(h, rc_y2))]
        }

        # (rois not used directly anymore by main since it scales them)
        return None, landmarks_dict