"""Loss functions for CBLS-CycleGAN (paper Section 3.2.2, eqs. 4-10).

  * adversarial  - eqs. 5-6 (vanilla log loss; LSGAN provided as an option)
  * cycle        - eq. 4 (L1)
  * identity     - either the classic unpaired CycleGAN identity (default) or
                   the paper's spectral/correlation morphology loss (eqs. 7-8),
                   selected by `LossConfig.identity_mode`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8


class GANLoss(nn.Module):
    """Adversarial loss over a PatchGAN output (eqs. 5-6)."""

    def __init__(self, mode: str = "vanilla"):
        super().__init__()
        self.mode = mode
        self.loss = nn.BCEWithLogitsLoss() if mode == "vanilla" else nn.MSELoss()

    def __call__(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
        return self.loss(prediction, target)


def cycle_loss(rec: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Cycle-consistency loss, eq. 4 (L1)."""
    return F.l1_loss(rec, real)


# --- paper identity / morphology loss (eqs. 7-8) ---------------------------

def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched Pearson correlation over the last dim. a, b: (B, N) -> (B,)."""
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    num = (a * b).sum(dim=-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + _EPS
    return num / den


def _psd(x: torch.Tensor) -> torch.Tensor:
    """Power spectral density via rFFT magnitude squared. (..., N) -> (..., N//2+1)."""
    spec = torch.fft.rfft(x, dim=-1)
    return spec.real ** 2 + spec.imag ** 2


def paper_identity_loss(real_in: torch.Tensor, fake_out: torch.Tensor,
                        real_target: torch.Tensor) -> torch.Tensor:
    """Spectral + correlation morphology loss of eqs. 7-8.

    For G1: real_in=x (AECG), fake_out=G1(x), real_target=y (reference FECG).
    Requires paired references, so it is only used when those are available.

    Term weights (2, 4, 1) and structure follow the paper. The third term as
    printed compares the input PSD to the generated PSD; we keep it faithful but
    guard it numerically. Lower is better, so it is minimized alongside the
    other generator objectives.
    """
    x = real_in.squeeze(1)
    g = fake_out.squeeze(1)
    y = real_target.squeeze(1)

    px, pg, py = _psd(x), _psd(g), _psd(y)

    # term 1: spectral correlation of generated vs target, normalized by the
    #         spectral correlation of input vs target. Pearson values are in
    #         [-1, 1]; the input/target correlation can be near zero, so the
    #         denominator is floored in magnitude to keep the ratio bounded.
    corr_yg = _pearson(py, pg)
    corr_yx = _pearson(py, px)
    denom = torch.sign(corr_yx) * corr_yx.abs().clamp(min=0.1)
    term1 = (1.0 - corr_yg / denom).mean()

    # term 2: waveform correlation of generated vs target.
    term2 = (1.0 - _pearson(y, g)).mean()

    # term 3: normalized difference of total signal power per segment
    #         ("p is the target signal power"), a bounded scalar ratio.
    pow_x = px.sum(dim=-1)
    pow_g = pg.sum(dim=-1)
    term3 = ((pow_x - pow_g).abs() / (pow_x.abs() + _EPS)).mean()

    return 2.0 * term1 + 4.0 * term2 + term3


def identity_loss(mode: str, generator, real_target: torch.Tensor,
                  real_in: torch.Tensor | None = None,
                  paired_target: torch.Tensor | None = None) -> torch.Tensor:
    """Dispatch identity loss.

    mode="l1":    classic CycleGAN identity - feeding a target-domain sample to
                  the generator should return it unchanged: ||G(y) - y||_1.
    mode="paper": eqs. 7-8 morphology loss; needs real_in (source) and
                  paired_target (reference in the target domain).
    """
    if mode == "l1":
        return F.l1_loss(generator(real_target), real_target)
    if mode == "paper":
        if real_in is None or paired_target is None:
            raise ValueError("paper identity loss requires real_in and paired_target")
        return paper_identity_loss(real_in, generator(real_in), paired_target)
    raise ValueError(f"unknown identity_mode: {mode}")
