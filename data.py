"""Datasets for CBLS-CycleGAN.

Two paths:
  * SyntheticFECGDataset - generates AECG = MECG + scaled FECG + noise together
    with the clean FECG and the FECG R-peak indices. Self-contained, used for
    the smoke test and for sanity-checking the training loop with no downloads.
  * load_wfdb_record - optional loader for the real PhysioNet databases the
    paper uses (ADFECGDB, NIFECGDB). Requires the `wfdb` package and the data
    files; raises a helpful error otherwise.

CycleGAN trains on two *unpaired* domains (AECG vs FECG). Each item therefore
returns a domain-A sample (AECG) and an independently shuffled domain-B sample
(FECG), plus the paired clean FECG and reference peaks for evaluation / the
optional paper identity loss.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import center_and_whiten


def _gaussian_pulse(length: int, center: int, width: float, amp: float) -> np.ndarray:
    t = np.arange(length)
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def _ecg_like(length: int, fs: int, bpm: float, amp: float,
              rng: np.random.Generator, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A crude but morphologically plausible ECG: P, QRS, T per beat.

    Returns (signal, r_peak_indices).
    """
    sig = np.zeros(length)
    rr = int(fs * 60.0 / bpm)
    peaks = []
    start = int(phase * rr)
    for r in range(start, length, rr):
        if 0 <= r < length:
            peaks.append(r)
        # P wave, QRS complex (Q,R,S), T wave
        sig += _gaussian_pulse(length, r - int(0.16 * fs), 0.02 * fs, 0.15 * amp)
        sig += _gaussian_pulse(length, r - int(0.02 * fs), 0.006 * fs, -0.2 * amp)
        sig += _gaussian_pulse(length, r, 0.008 * fs, amp)
        sig += _gaussian_pulse(length, r + int(0.02 * fs), 0.006 * fs, -0.25 * amp)
        sig += _gaussian_pulse(length, r + int(0.20 * fs), 0.04 * fs, 0.3 * amp)
    sig += rng.normal(0, 0.01 * amp, length)
    return sig, np.array(peaks, dtype=int)


class SyntheticFECGDataset(Dataset):
    def __init__(self, n: int = 256, length: int = 1024, fs: int = 500, seed: int = 0):
        self.length = length
        self.fs = fs
        rng = np.random.default_rng(seed)
        self.aecg, self.fecg, self.peaks = [], [], []
        for _ in range(n):
            m_bpm = rng.uniform(60, 90)      # maternal heart rate
            f_bpm = rng.uniform(120, 160)    # fetal heart rate (faster)
            mecg, _ = _ecg_like(length, fs, m_bpm, amp=1.0, rng=rng,
                                phase=rng.uniform(0, 1))
            fecg, fpeaks = _ecg_like(length, fs, f_bpm, amp=0.25, rng=rng,
                                     phase=rng.uniform(0, 1))
            noise = rng.normal(0, 0.03, length)
            aecg = mecg + fecg + noise

            aecg = center_and_whiten(aecg).ravel().astype(np.float32)
            fecg = center_and_whiten(fecg).ravel().astype(np.float32)
            self.aecg.append(aecg)
            self.fecg.append(fecg)
            self.peaks.append(fpeaks)
        self._perm = rng.permutation(n)      # unpaired domain-B ordering

    def __len__(self) -> int:
        return len(self.aecg)

    def __getitem__(self, idx: int) -> dict:
        b = self._perm[idx]
        return {
            "aecg": torch.from_numpy(self.aecg[idx]).unsqueeze(0),       # domain A
            "fecg_unpaired": torch.from_numpy(self.fecg[b]).unsqueeze(0),  # domain B
            "fecg_paired": torch.from_numpy(self.fecg[idx]).unsqueeze(0),  # GT for idx
            "peaks": self.peaks[idx],
        }


def collate(batch: list[dict]) -> dict:
    return {
        "aecg": torch.stack([b["aecg"] for b in batch]),
        "fecg_unpaired": torch.stack([b["fecg_unpaired"] for b in batch]),
        "fecg_paired": torch.stack([b["fecg_paired"] for b in batch]),
        "peaks": [b["peaks"] for b in batch],
    }


def load_wfdb_record(path: str, aecg_channels: list[int], fecg_channel: int):
    """Load a real PhysioNet record (ADFECGDB / NIFECGDB).

    Returns (aecg_channels_array, fecg_array, fs). Requires `pip install wfdb`
    and the downloaded record. Apply `preprocessing.preprocess` + `segment`
    afterwards to build a training set.
    """
    try:
        import wfdb
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Reading real PhysioNet records needs the 'wfdb' package: "
            "pip install wfdb. Download ADFECGDB from "
            "https://physionet.org/content/adfecgdb/"
        ) from exc
    record = wfdb.rdrecord(path)
    sig = record.p_signal.T  # (channels, samples)
    fs = record.fs
    return sig[aecg_channels], sig[fecg_channel], fs
