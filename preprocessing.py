"""AECG/FECG preprocessing (paper Section 3.2.1, eqs. 1-3).

Pipeline:
    1. baseline removal  - subtract a 5 Hz low-pass (forward/backward) estimate,
       avoiding the phase lag of high-order band-pass filters.
    2. powerline notch   - zero-phase notch at the dominant 50/60 Hz line
       frequency (chosen by comparing power density) plus harmonics.
    3. impulse removal   - 60 ms moving-median filter; samples whose deviation
       exceeds a threshold are replaced by the local mean.
    4. center + whiten   - subtract the mean (eq. 1) and PCA-whiten across
       channels (eqs. 2-3).
    5. segment           - 1024-sample windows with 24-sample overlap.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch, welch


def remove_baseline(signal: np.ndarray, fs: int, cutoff: float = 5.0) -> np.ndarray:
    """High-pass by subtracting a first-order low-pass baseline estimate."""
    b, a = butter(1, cutoff / (0.5 * fs), btype="low")
    baseline = filtfilt(b, a, signal)
    return signal - baseline


def _dominant_line_freq(signal: np.ndarray, fs: int) -> float:
    """Return 50 or 60 Hz, whichever carries more power (paper heuristic)."""
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), 4 * fs))
    p50 = psd[np.argmin(np.abs(freqs - 50))]
    p60 = psd[np.argmin(np.abs(freqs - 60))]
    return 50.0 if p50 >= p60 else 60.0


def remove_powerline(signal: np.ndarray, fs: int, q: float = 30.0,
                     n_harmonics: int = 3) -> np.ndarray:
    """Zero-phase notch at the dominant line frequency and its harmonics."""
    f0 = _dominant_line_freq(signal, fs)
    out = signal
    for k in range(1, n_harmonics + 1):
        freq = f0 * k
        if freq >= 0.5 * fs:
            break
        b, a = iirnotch(freq / (0.5 * fs), q)
        out = filtfilt(b, a, out)
    return out


def remove_impulse(signal: np.ndarray, fs: int, win_ms: float = 60.0,
                   k: float = 3.0) -> np.ndarray:
    """Replace impulse artifacts using a moving-median filter."""
    win = max(3, int(win_ms / 1000.0 * fs) | 1)  # odd window
    med = median_filter(signal, size=win, mode="nearest")
    diff = np.abs(signal - med)
    threshold = k * np.median(diff) + 1e-12
    out = signal.copy()
    mask = diff > threshold
    out[mask] = med[mask]
    return out


def center_and_whiten(channels: np.ndarray) -> np.ndarray:
    """Center (eq. 1) and PCA-whiten (eqs. 2-3) a (C, N) multichannel array."""
    channels = np.atleast_2d(channels).astype(np.float64)
    centered = channels - channels.mean(axis=1, keepdims=True)
    cov = np.cov(centered)
    if np.ndim(cov) == 0:  # single channel -> unit-variance scaling
        std = np.sqrt(cov) + 1e-12
        return centered / std
    eigvals, eigvecs = np.linalg.eigh(cov)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(eigvals, 1e-12, None)))
    whiten = eigvecs @ d_inv_sqrt @ eigvecs.T          # V D^-1/2 V^T  (eq. 3)
    return whiten @ centered


def preprocess(signal: np.ndarray, fs: int) -> np.ndarray:
    """Full single-channel preprocessing chain (steps 1-4)."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    x = remove_baseline(x, fs)
    x = remove_powerline(x, fs)
    x = remove_impulse(x, fs)
    x = center_and_whiten(x).ravel()
    return x


def segment(signal: np.ndarray, length: int = 1024, overlap: int = 24) -> np.ndarray:
    """Slice into (num_segments, length) windows with the given overlap."""
    x = np.asarray(signal).ravel()
    step = length - overlap
    segments = [x[s:s + length] for s in range(0, len(x) - length + 1, step)]
    return np.stack(segments) if segments else np.empty((0, length))
