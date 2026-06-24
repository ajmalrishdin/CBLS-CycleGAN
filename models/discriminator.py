"""PatchGAN discriminator for CBLS-CycleGAN (paper Section 3.2.2, Fig. 7).

A 1D PatchGAN. Rather than collapsing the signal to a single real/fake scalar,
it outputs a vector of per-patch logits so the adversarial signal focuses on
local waveform detail. With the default config the length flow is exactly the
paper's Fig. 7:

    (1, 1024) --conv s2--> (64, 512) --> (128, 256) --> (256, 128)
              --> (512, 64) --> (1024, 32) --conv s1--> (1, 31)

All downsampling convs use kernel 2, stride 2, LeakyReLU(0.2); intermediate
blocks add BatchNorm. The final conv uses stride 1 (1024 -> 31 patches).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from config import DiscriminatorConfig


class PatchGANDiscriminator(nn.Module):
    def __init__(self, dcfg: DiscriminatorConfig):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for i, out_ch in enumerate(dcfg.channels):
            layers.append(nn.Conv1d(in_ch, out_ch, dcfg.kernel, stride=dcfg.stride))
            if i > 0:  # first layer has no BatchNorm (standard PatchGAN, matches Fig. 7)
                layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.LeakyReLU(dcfg.leaky_slope, inplace=True))
            in_ch = out_ch
        # final stride-1 conv -> single-channel patch map
        layers.append(nn.Conv1d(in_ch, 1, dcfg.kernel, stride=1))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L) -> (B, 1, num_patches)
        return self.model(x)
