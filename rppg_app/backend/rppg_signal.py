import numpy as np
from collections import deque
import time

class RPPGSignal:

    def __init__(self, buffer_size=600):
        self.buffer_size = buffer_size
        self.rgb_buffer = deque(maxlen=buffer_size)      # SNR-weighted fused signal
        self.raw_rgb_buffer = deque(maxlen=buffer_size)  # Simple average signal
        self.timestamps = deque(maxlen=buffer_size)

    def extract_rgb_signal(self, rois):
        """
        Fuses RGB signals from multiple ROIs using SNR-weighting.
        Also maintains a raw average signal for comparison.
        """
        if rois is None:
            return None

        roi_data = []
        raw_rgbs = []
        for name, roi in rois.items():
            if roi is not None and roi.size > 0:
                avg_bgr = np.mean(roi, axis=(0, 1))
                rgb = np.array([avg_bgr[2], avg_bgr[1], avg_bgr[0]])
                raw_rgbs.append(rgb)
                
                # Calculate local variance as a proxy for noise/shimmer
                std_dev = np.std(roi) 
                weight = 1.0 / (std_dev + 1e-6)
                roi_data.append((rgb, weight))

        if not roi_data:
            return None

        # 1. Simple Average for "Raw" visualization
        raw_fused = np.mean(raw_rgbs, axis=0)
        self.raw_rgb_buffer.append(raw_fused)

        # 2. SNR-Weighted Fusion for calculation
        total_weight = sum(d[1] for d in roi_data)
        fused_rgb = np.zeros(3)
        for rgb, weight in roi_data:
            fused_rgb += rgb * (weight / total_weight)

        self.rgb_buffer.append(fused_rgb)
        self.timestamps.append(time.time())

        return fused_rgb

    def get_pos_signal(self, use_raw=False):
        """
        Implements the POS (Plane-Orthogonal-to-Skin) algorithm.
        """
        rgb = np.array(self.raw_rgb_buffer if use_raw else self.rgb_buffer)

        if len(rgb) < 32:
            return np.array([])

        # normalize
        mean_rgb = np.mean(rgb, axis=0)
        rgb_norm = rgb / mean_rgb

        # POS projection
        S1 = rgb_norm[:,1] - rgb_norm[:,2]
        S2 = rgb_norm[:,1] + rgb_norm[:,2] - 2*rgb_norm[:,0]

        alpha = np.std(S1) / (np.std(S2) + 1e-6)

        h = S1 - alpha * S2

        h = h - np.mean(h)

        return h

    def get_actual_fps(self, window_size=100):
        """
        Calculates the real-time sampling rate based on recorded timestamps.
        This is more accurate than relying on the video header.
        """
        if len(self.timestamps) < 10:
            return None
            
        # Look at the last N frames to get a stable recent FPS
        ts = list(self.timestamps)[-window_size:]
        if len(ts) < 2:
            return None
            
        duration = ts[-1] - ts[0]
        if duration <= 0:
            return None
            
        actual_fps = (len(ts) - 1) / duration
        return actual_fps

    def clear(self):
        self.rgb_buffer.clear()
        self.raw_rgb_buffer.clear()
        self.timestamps.clear()