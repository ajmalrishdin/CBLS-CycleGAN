"""Smoke test: verify shapes, a few training steps, and the metric pipeline.

Runs end-to-end on synthetic data in well under a minute on CPU. Use this to
confirm the implementation is wired correctly before pointing it at real data:

    python smoke_test.py
"""
from __future__ import annotations

import numpy as np
import torch

from config import Config
from metrics import fqrs_detection, signal_quality
from models import CNNBiLSTMGenerator, PatchGANDiscriminator
from preprocessing import preprocess, segment
from train import train


def check_shapes(cfg: Config) -> None:
    L = cfg.signal.segment_length
    g = CNNBiLSTMGenerator(cfg.generator, cfg.signal)
    d = PatchGANDiscriminator(cfg.discriminator)
    x = torch.randn(4, 1, L)
    y = g(x)
    p = d(x)
    assert y.shape == (4, 1, L), f"generator out {y.shape}, expected (4,1,{L})"
    assert p.shape[0] == 4 and p.shape[1] == 1, f"discriminator out {p.shape}"
    n_params = sum(p.numel() for p in g.parameters())
    print(f"[shapes] generator out {tuple(y.shape)}, "
          f"discriminator out {tuple(p.shape)} (patch map), "
          f"G params {n_params/1e6:.1f}M  OK")


def check_preprocessing(cfg: Config) -> None:
    fs = cfg.signal.sample_rate
    t = np.arange(3 * fs) / fs
    raw = (np.sin(2 * np.pi * 1.5 * t)          # baseline wander
           + 0.5 * np.sin(2 * np.pi * 50 * t)   # powerline
           + 0.1 * np.random.randn(len(t)))
    raw[100] += 8.0                              # impulse artifact
    clean = preprocess(raw, fs)
    segs = segment(clean, cfg.signal.segment_length, cfg.signal.overlap)
    assert np.all(np.isfinite(clean)), "preprocessing produced non-finite values"
    assert segs.shape[1] == cfg.signal.segment_length, f"segment width {segs.shape}"
    print(f"[preproc] {len(raw)} samples -> {segs.shape[0]} segments "
          f"of {segs.shape[1]}  OK")


def check_training(cfg: Config) -> None:
    cfg.train.epochs = 1
    cfg.train.batch_size = 8
    cfg.train.log_every = 5
    last = train(cfg, n_synth=64, max_steps=8)
    assert np.isfinite(last["G"]) and np.isfinite(last["D"]), "non-finite loss"
    print(f"[train] 8 steps ran; final G {last['G']:.3f} D {last['D']:.3f}  OK")


def check_metrics(cfg: Config) -> None:
    fs = cfg.signal.sample_rate
    ref = np.zeros(cfg.signal.segment_length)
    peaks = np.arange(100, cfg.signal.segment_length, 250)
    for pk in peaks:
        ref[pk] = 1.0
    pred = ref + 0.05 * np.random.randn(len(ref))
    q = signal_quality(pred, ref)
    det = fqrs_detection(pred, peaks, fs)
    assert 0 <= det["F1"] <= 100, "F1 out of range"
    print(f"[metrics] R2 {q['R2']:.3f} SNR {q['SNR']:.1f}dB | "
          f"Se {det['Se']:.0f}% PPV {det['PPV']:.0f}% F1 {det['F1']:.0f}%  OK")


def main() -> None:
    cfg = Config()
    cfg.train.device = "cpu"
    check_shapes(cfg)
    check_preprocessing(cfg)
    check_metrics(cfg)
    check_training(cfg)
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
