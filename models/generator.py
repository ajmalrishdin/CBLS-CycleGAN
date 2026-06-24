"""CNN-BiLSTM generator for CBLS-CycleGAN (paper Section 3.2.2, Figs. 3-4).

Pipeline for an input AECG segment of shape (B, 1, L):
    1. CNN module - 3 conv blocks (Conv1d -> BatchNorm -> LeakyReLU -> MaxPool).
       Channels grow 1->64->128->256; each MaxPool halves the length so
       L -> L/8 with 256 feature channels. This extracts the morphological
       (spatial) features.
    2. Dropout(0.5).
    3. BiLSTM module - the conv feature map is read as a length-(L/8) sequence
       of 256-dim vectors and passed through a bidirectional LSTM, which models
       the temporal dependencies (P-wave / QRS / ST ordering).
    4. Output module - a fully connected layer reconstructs the FECG segment at
       the original length L (paper: "fully connected layer at the end").

Where the paper is schematic (the "Dense(1024)" box and the three parallel CNN
streams in Fig. 3) we use the clean, standard CNN->LSTM contract: the conv
feature map is fed directly to the BiLSTM as a sequence, and the dense layer is
the final reconstruction head. This preserves the paper's intent - CNN for
spatial features, BiLSTM for temporal features, FC for reconstruction - without
inventing unstated dimensions.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from config import GeneratorConfig, SignalConfig


class ConvBlock(nn.Module):
    """Conv1d -> BatchNorm -> LeakyReLU -> MaxPool (one block of Fig. 4)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, pool: int, slope: float):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding="same")
        self.norm = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(slope, inplace=True)
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.norm(self.conv(x))))


class CNNBiLSTMGenerator(nn.Module):
    def __init__(self, gcfg: GeneratorConfig, scfg: SignalConfig):
        super().__init__()
        self.seq_len = scfg.segment_length

        blocks = []
        in_ch = 1
        for out_ch in gcfg.cnn_channels:
            blocks.append(ConvBlock(in_ch, out_ch, gcfg.conv_kernel,
                                    gcfg.pool_kernel, gcfg.leaky_slope))
            in_ch = out_ch
        self.cnn = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(gcfg.dropout)

        feat_channels = gcfg.cnn_channels[-1]
        # length after N max-pools of factor `pool_kernel`
        self.reduced_len = scfg.segment_length // (gcfg.pool_kernel ** len(gcfg.cnn_channels))

        self.bilstm = nn.LSTM(
            input_size=feat_channels,
            hidden_size=gcfg.lstm_hidden,
            num_layers=gcfg.lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Output module: flatten the BiLSTM sequence and reconstruct length L.
        flat = self.reduced_len * gcfg.lstm_hidden * 2
        self.head = nn.Linear(flat, scfg.segment_length)
        self.out_activation = gcfg.out_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        feat = self.cnn(x)                  # (B, C, L/8)
        feat = self.dropout(feat)
        seq = feat.transpose(1, 2)          # (B, L/8, C)  sequence for the LSTM
        seq, _ = self.bilstm(seq)           # (B, L/8, 2*hidden)
        flat = seq.reshape(seq.size(0), -1)
        out = self.head(flat)               # (B, L)
        if self.out_activation == "tanh":
            out = torch.tanh(out)
        return out.unsqueeze(1)             # (B, 1, L)
