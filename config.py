"""Configuration for CBLS-CycleGAN (CNN-BiLSTM CycleGAN) FECG extraction.

All defaults follow the paper where stated:
    Yang, Chen & Wu (2024). "Enhancing Fetal Electrocardiogram Signal
    Extraction Accuracy through a CycleGAN Utilizing Combined CNN-BiLSTM
    Architecture." Sensors 24(9):2948.  https://doi.org/10.3390/s24092948

Values the paper does not specify (batch size, BiLSTM hidden size, the cycle
weight lambda, identity weights) carry conventional CycleGAN defaults and are
flagged with a comment.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SignalConfig:
    sample_rate: int = 500          # paper resamples everything to 500 Hz
    segment_length: int = 1024      # paper segments into 1024-sample windows
    overlap: int = 24               # 24-sample overlap front & back


@dataclass
class GeneratorConfig:
    # CNN module: 3 conv blocks, channels grow by x2 (Fig. 4).
    cnn_channels: tuple[int, ...] = (64, 128, 256)
    conv_kernel: int = 15           # not specified by paper; odd for symmetric 'same' padding
    pool_kernel: int = 2            # MaxPool halves length each block
    leaky_slope: float = 0.2
    dropout: float = 0.5            # Dropout(0.5) before the dense layer (Fig. 4)
    dense_units: int = 1024         # "Dense(1024)" feeding the BiLSTM (Fig. 4)
    # BiLSTM module.
    lstm_hidden: int = 128          # not specified; conventional default
    lstm_layers: int = 1
    out_activation: str = "none"    # "none" | "tanh"


@dataclass
class DiscriminatorConfig:
    # PatchGAN, exactly as Fig. 7.
    channels: tuple[int, ...] = (64, 128, 256, 512, 1024)
    kernel: int = 2
    stride: int = 2
    leaky_slope: float = 0.2        # alpha = 0.2 (paper)


@dataclass
class LossConfig:
    # eq. 9: L = lambda*L_cycle + L_GAN(G1,Dy) + L_GAN(G2,Dx) + L_id(G1) + L_id(G2)
    lambda_cycle: float = 10.0      # weight not given by paper; standard CycleGAN value
    lambda_identity: float = 1.0    # eq. 9 applies identity with weight 1
    gan_mode: str = "vanilla"       # "vanilla" (eqs 5-6, log loss) | "lsgan"
    # "paper": the spectral/correlation morphology loss of eqs 7-8 (needs paired refs).
    # "l1": the classic unpaired CycleGAN identity loss G(y)~=y. Default to l1 for
    # stability and so the model can train without paired ground truth.
    identity_mode: str = "l1"


@dataclass
class TrainConfig:
    epochs: int = 80                # "training rounds" = 80 (Table 3)
    batch_size: int = 16            # not specified by paper
    lr: float = 1e-4                # initial learning rate (Table 3)
    beta1: float = 0.9              # Adam beta1 (Table 3)
    beta2: float = 0.999            # Adam beta2 (Table 3)
    pool_size: int = 50             # fake-sample replay buffer (standard CycleGAN)
    log_every: int = 50
    save_every: int = 10
    device: str = "auto"            # "auto" | "cpu" | "cuda" | "mps"
    seed: int = 42


@dataclass
class Config:
    signal: SignalConfig = field(default_factory=SignalConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    checkpoint_dir: str = "checkpoints"
