import numpy as np
from scipy.fft import rfft, rfftfreq

class SignalQuality:
    @staticmethod
    def compute_snr(signal, fps, heart_rate_bpm):
        """
        Calculates Signal-to-Noise Ratio (SNR) as a proxy for confidence.
        SNR is defined as the ratio of power in the HR peak (+/- harmonics) 
        to the power in the rest of the spectrum.
        """
    @staticmethod
    def compute_snr(signal, fps, heart_rate_bpm):
        """
        Robust SNR calculation for noisy/compressed signals.
        """
        # Lower requirement for initial feedback
        if len(signal) < fps * 3 or heart_rate_bpm <= 0:
            return 0.0
            
        # 1. FFT (No padding here to stay true to signal resolution)
        n = len(signal)
        freqs = rfftfreq(n, 1/fps)
        fft_vals = np.abs(rfft(signal))
        psd = fft_vals**2
        
        # 2. Define the signal band around the estimated HR
        hr_freq = heart_rate_bpm / 60.0
        # Wider band for compressed video jitter (0.15 Hz = +/- 9 BPM)
        band_half_width = 0.15 
        
        signal_mask = (freqs >= (hr_freq - band_half_width)) & (freqs <= (hr_freq + band_half_width))
        signal_power = np.sum(psd[signal_mask])
        
        # Total power in the biological range (0.7 - 3.5 Hz)
        total_range_mask = (freqs >= 0.7) & (freqs <= 3.5)
        total_power = np.sum(psd[total_range_mask])
        
        if total_power <= 0:
            return 0.0
            
        # Calculate ratio
        ratio = signal_power / (total_power - signal_power + 1e-6)
        
        # Convert to a smoother Confidence metric (0-1)
        # Using a sigmoid-like mapping for better UI feedback
        conf = 1.0 / (1.0 + np.exp(-5.0 * (ratio - 0.2)))
        
        return np.clip(conf, 0, 1)

    @staticmethod
    def simple_quality(signal):
        """Fallback: checks standard deviation to detect excessive motion or low light."""
        if len(signal) < 10: return 0.5
        std = np.std(signal)
        if std < 0.1: return 0.2 # No signal/static
        if std > 10.0: return 0.3 # High noise/motion
        return 0.9
