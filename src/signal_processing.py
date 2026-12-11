"""Cycle-domain signal processing helpers. Samples are operating cycles, not vibration."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, savgol_filter

def moving_average(x, window=5):
    x = np.asarray(x, dtype=float)
    if window < 1 or window > len(x): raise ValueError("window must be in [1, signal length]")
    return np.convolve(x, np.ones(window) / window, mode="same")

def butterworth_lowpass(x, cutoff=0.15, order=3):
    """Zero-phase low-pass; normalized cutoff is relative to Nyquist (0..1)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 4 or not 0 < cutoff < 1: raise ValueError("Need >=4 samples and cutoff between 0 and 1")
    sos = butter(order, cutoff, btype="low", output="sos")
    return sosfiltfilt(sos, x)

def savitzky_golay(x, window=7, polyorder=2):
    """Local polynomial smoothing; window must be odd and exceed polyorder."""
    x = np.asarray(x, dtype=float)
    if window % 2 == 0 or window > len(x) or window <= polyorder:
        raise ValueError("window must be odd, <= signal length and > polyorder")
    return savgol_filter(x, window, polyorder)

def fft_spectrum(x, samples_per_cycle=1.0):
    """Single-sided trend spectrum. Frequencies are cycles^-1 under uniform sampling."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or samples_per_cycle <= 0: raise ValueError("Need >=2 samples and positive sample rate")
    centered = x - np.mean(x)
    amp = np.abs(np.fft.rfft(centered)) / len(centered)
    if len(amp) > 2: amp[1:-1] *= 2
    return np.fft.rfftfreq(len(centered), d=1 / samples_per_cycle), amp
