import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq

class HeartRateEstimator:
    def __init__(self, fps=30):
        self.fps = fps
        # Frequency range for human heart rate: 42 to 240 BPM
        self.low_freq = 0.7  # ~42 BPM
        self.high_freq = 4.0 # ~240 BPM

    def bandpass_filter(self, signal):
        """Applies a 3rd order Butterworth bandpass filter."""
        nyquist = 0.5 * self.fps
        low = self.low_freq / nyquist
        high = self.high_freq / nyquist
        
        # Ensure high is less than 1.0 (Nyquist limit)
        if high >= 1.0:
            high = 0.99
            
        b, a = butter(3, [low, high], btype='band')
        
        # signal must be long enough for filtfilt padding
        if len(signal) <= 9: # padlen = 3*(max(len(a), len(b))-1)
            return signal
            
        return filtfilt(b, a, signal)

    def estimate_hr(self, signal):
        """
        Estimates BPM using FFT on filtered signal.
        Optimal signal length is usually 5-10 seconds (150-300 frames @ 30fps).
        """
        if len(signal) < self.fps * 2:  # Need at least 2 seconds
            return 0
            
        # 1. Detrend (remove linear trend)
        detrended = signal - np.mean(signal)
        
        # 2. Filter
        filtered = self.bandpass_filter(detrended)
        
        # 3. Windowing (apply Hanning window to reduce spectral leakage)
        window = np.hanning(len(filtered))
        windowed = filtered * window
        
        # 4. FFT with Super-Resolution (20x Padding)
        n_fft = max(2048, len(windowed) * 20)
        freqs = rfftfreq(n_fft, 1/self.fps)
        fft_vals = np.abs(rfft(windowed, n=n_fft))
        
        # Find peak in the physiological range (0.7 - 3.5 Hz)
        mask = (freqs >= 0.7) & (freqs <= 3.5)
        if not np.any(mask):
            return 0
            
        peak_idx = np.argmax(fft_vals[mask])
        final_bpm = freqs[mask][peak_idx] * 60
        
        return round(final_bpm, 1)
