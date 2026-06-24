"""Evaluation metrics for CBLS-CycleGAN (paper Section 3.4, eqs. 12-19).

Signal-quality metrics (vs a reference FECG):
    MSE  (eq. 12), MAE (eq. 13), R^2 (eq. 14), SNR (eq. 15).

FQRS compound-wave detection metrics:
    Se, PPV, ACC, F1 (eqs. 16-19), using a Pan-Tompkins-style R-peak detector
    and matching detections to references within a 50 ms tolerance (paper).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def mse(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean((pred - ref) ** 2))


def mae(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - ref)))


def r2(pred: np.ndarray, ref: np.ndarray) -> float:
    ss_res = np.sum((pred - ref) ** 2)
    ss_tot = np.sum((ref - np.mean(ref)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def snr(pred: np.ndarray, ref: np.ndarray) -> float:
    """SNR per eq. 15: 10 log10( sum(pred^2) / sum((pred-ref)^2) )."""
    signal = np.sum(pred ** 2)
    noise = np.sum((pred - ref) ** 2)
    return float(10.0 * np.log10(signal / (noise + 1e-12)))


def signal_quality(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    return {"MSE": mse(pred, ref), "MAE": mae(pred, ref),
            "R2": r2(pred, ref), "SNR": snr(pred, ref)}


# --- FQRS detection (Pan-Tompkins style) -----------------------------------

def detect_rpeaks(signal: np.ndarray, fs: int) -> np.ndarray:
    """Lightweight Pan-Tompkins R-peak detector.

    Bandpass -> derivative -> square -> moving-window integration -> peak pick.
    Returns sample indices of detected R-peaks.
    """
    signal = np.asarray(signal, dtype=np.float64).ravel()
    nyq = 0.5 * fs
    low, high = 5.0 / nyq, min(40.0 / nyq, 0.99)
    b, a = butter(1, [low, high], btype="band")
    filtered = filtfilt(b, a, signal)

    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    win = max(1, int(0.150 * fs))           # 150 ms integration window
    integrated = np.convolve(squared, np.ones(win) / win, mode="same")

    thresh = 0.3 * np.mean(integrated) + 0.2 * np.max(integrated)
    distance = max(1, int(0.25 * fs))       # refractory ~250 ms (>240 bpm guard)
    peaks, _ = find_peaks(integrated, height=thresh, distance=distance)
    return peaks


def _match(detected: np.ndarray, reference: np.ndarray, tol: int) -> tuple[int, int, int]:
    """Greedy nearest-match within tolerance. Returns (TP, FP, FN)."""
    ref = list(reference)
    tp = 0
    used = [False] * len(ref)
    for d in detected:
        best, best_dist = -1, tol + 1
        for i, r in enumerate(ref):
            if used[i]:
                continue
            dist = abs(d - r)
            if dist <= tol and dist < best_dist:
                best, best_dist = i, dist
        if best >= 0:
            used[best] = True
            tp += 1
    fp = len(detected) - tp
    fn = len(ref) - tp
    return tp, fp, fn


def fqrs_detection(pred: np.ndarray, reference_peaks: np.ndarray,
                   fs: int) -> dict[str, float]:
    """Se, PPV, ACC, F1 (eqs. 16-19) for FQRS detection on an extracted signal.

    `reference_peaks` are ground-truth FQRS sample indices (from a database
    annotation). Matching tolerance is 50 ms (paper).
    """
    detected = detect_rpeaks(pred, fs)
    tol = int(0.050 * fs)
    tp, fp, fn = _match(detected, np.asarray(reference_peaks), tol)
    se = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    ppv = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    acc = tp / (tp + fn + fp) * 100 if (tp + fn + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fn + fp) * 100 if (2 * tp + fn + fp) else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Se": se, "PPV": ppv, "ACC": acc, "F1": f1}
