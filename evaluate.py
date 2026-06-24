"""Evaluate a trained CBLS-CycleGAN generator (paper Section 3.4).

Loads a checkpoint, runs G1 (AECG->FECG) over a dataset, and reports the
signal-quality metrics (MSE/MAE/R2/SNR) against the paired reference FECG plus
FQRS detection metrics (Se/PPV/ACC/F1).

    python evaluate.py --checkpoint checkpoints/ckpt_final.pt --n-synth 64
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from data import SyntheticFECGDataset, collate
from metrics import fqrs_detection, signal_quality
from models import CNNBiLSTMGenerator
from train import resolve_device


@torch.no_grad()
def evaluate(cfg: Config, checkpoint: str | None, n_synth: int = 64) -> dict:
    device = resolve_device(cfg.train.device)
    g1 = CNNBiLSTMGenerator(cfg.generator, cfg.signal).to(device)
    if checkpoint:
        state = torch.load(checkpoint, map_location=device)
        g1.load_state_dict(state["g1"])
    g1.eval()

    dataset = SyntheticFECGDataset(n=n_synth, length=cfg.signal.segment_length,
                                   fs=cfg.signal.sample_rate, seed=123)
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size,
                        collate_fn=collate)

    quality, det = [], []
    for batch in loader:
        pred = g1(batch["aecg"].to(device)).cpu().numpy()
        ref = batch["fecg_paired"].numpy()
        for i in range(pred.shape[0]):
            quality.append(signal_quality(pred[i, 0], ref[i, 0]))
            det.append(fqrs_detection(pred[i, 0], batch["peaks"][i],
                                      cfg.signal.sample_rate))

    def avg(rows: list[dict], key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    result = {
        "MSE": avg(quality, "MSE"), "MAE": avg(quality, "MAE"),
        "R2": avg(quality, "R2"), "SNR": avg(quality, "SNR"),
        "Se": avg(det, "Se"), "PPV": avg(det, "PPV"),
        "ACC": avg(det, "ACC"), "F1": avg(det, "F1"),
    }
    print("Signal quality:  "
          f"MSE {result['MSE']:.4f}  MAE {result['MAE']:.4f}  "
          f"R2 {result['R2']:.4f}  SNR {result['SNR']:.2f}")
    print("FQRS detection:  "
          f"Se {result['Se']:.2f}%  PPV {result['PPV']:.2f}%  "
          f"ACC {result['ACC']:.2f}%  F1 {result['F1']:.2f}%")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate CBLS-CycleGAN")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--n-synth", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg = Config()
    cfg.train.device = args.device
    evaluate(cfg, args.checkpoint, args.n_synth)


if __name__ == "__main__":
    main()
