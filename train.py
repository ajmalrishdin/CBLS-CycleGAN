"""CBLS-CycleGAN training loop (paper Section 3.3).

Two generators (G1: AECG->FECG, G2: FECG->AECG) and two PatchGAN
discriminators (D_y over FECG, D_x over AECG), trained adversarially with cycle
and identity losses (eq. 9), Adam(lr=1e-4, betas=(0.9, 0.999)), 80 epochs.

Run with synthetic data (no downloads):
    python train.py --epochs 5 --batch-size 8 --n-synth 128

Wire in real PhysioNet data via data.load_wfdb_record + preprocessing.
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from data import SyntheticFECGDataset, collate
from losses import GANLoss, cycle_loss, identity_loss
from models import CNNBiLSTMGenerator, PatchGANDiscriminator


class ReplayBuffer:
    """Pool of previously generated samples (standard CycleGAN trick)."""

    def __init__(self, size: int, rng: random.Random):
        self.size = size
        self.data: list[torch.Tensor] = []
        self.rng = rng

    def push_pop(self, samples: torch.Tensor) -> torch.Tensor:
        out = []
        for s in samples:
            s = s.unsqueeze(0)
            if len(self.data) < self.size:
                self.data.append(s)
                out.append(s)
            elif self.rng.random() > 0.5:
                i = self.rng.randint(0, self.size - 1)
                out.append(self.data[i].clone())
                self.data[i] = s
            else:
                out.append(s)
        return torch.cat(out, dim=0)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_models(cfg: Config, device: torch.device):
    g1 = CNNBiLSTMGenerator(cfg.generator, cfg.signal).to(device)  # AECG -> FECG
    g2 = CNNBiLSTMGenerator(cfg.generator, cfg.signal).to(device)  # FECG -> AECG
    d_y = PatchGANDiscriminator(cfg.discriminator).to(device)      # over FECG
    d_x = PatchGANDiscriminator(cfg.discriminator).to(device)      # over AECG
    return g1, g2, d_y, d_x


def train(cfg: Config, n_synth: int = 256, max_steps: int | None = None) -> dict:
    device = resolve_device(cfg.train.device)
    set_seed(cfg.train.seed)
    print(f"device: {device}")

    dataset = SyntheticFECGDataset(n=n_synth, length=cfg.signal.segment_length,
                                   fs=cfg.signal.sample_rate, seed=cfg.train.seed)
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=True,
                        collate_fn=collate, drop_last=True)

    g1, g2, d_y, d_x = build_models(cfg, device)
    gan = GANLoss(cfg.loss.gan_mode)
    betas = (cfg.train.beta1, cfg.train.beta2)
    opt_g = torch.optim.Adam(list(g1.parameters()) + list(g2.parameters()),
                             lr=cfg.train.lr, betas=betas)
    opt_d = torch.optim.Adam(list(d_y.parameters()) + list(d_x.parameters()),
                             lr=cfg.train.lr, betas=betas)

    rng = random.Random(cfg.train.seed)
    pool_fake_y = ReplayBuffer(cfg.train.pool_size, rng)
    pool_fake_x = ReplayBuffer(cfg.train.pool_size, rng)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    lam_c, lam_i = cfg.loss.lambda_cycle, cfg.loss.lambda_identity
    step = 0
    last = {}

    for epoch in range(cfg.train.epochs):
        for batch in loader:
            real_x = batch["aecg"].to(device)            # AECG (domain A)
            real_y = batch["fecg_unpaired"].to(device)   # FECG (domain B)
            paired_y = batch["fecg_paired"].to(device)

            # ---- generators ----
            opt_g.zero_grad()
            fake_y = g1(real_x)            # G1: A -> B
            fake_x = g2(real_y)            # G2: B -> A
            rec_x = g2(fake_y)            # cycle A -> B -> A
            rec_y = g1(fake_x)            # cycle B -> A -> B

            loss_gan = gan(d_y(fake_y), True) + gan(d_x(fake_x), True)
            loss_cycle = cycle_loss(rec_x, real_x) + cycle_loss(rec_y, real_y)

            if cfg.loss.identity_mode == "paper":
                loss_id = identity_loss("paper", g1, real_y, real_in=real_x,
                                        paired_target=paired_y)
            else:
                loss_id = identity_loss("l1", g1, real_y) + identity_loss("l1", g2, real_x)

            loss_g = loss_gan + lam_c * loss_cycle + lam_i * loss_id
            loss_g.backward()
            opt_g.step()

            # ---- discriminators ----
            opt_d.zero_grad()
            fy = pool_fake_y.push_pop(fake_y.detach())
            fx = pool_fake_x.push_pop(fake_x.detach())
            loss_d_y = 0.5 * (gan(d_y(real_y), True) + gan(d_y(fy), False))
            loss_d_x = 0.5 * (gan(d_x(real_x), True) + gan(d_x(fx), False))
            loss_d = loss_d_y + loss_d_x
            loss_d.backward()
            opt_d.step()

            last = {"G": loss_g.item(), "D": loss_d.item(),
                    "gan": loss_gan.item(), "cycle": loss_cycle.item(),
                    "id": loss_id.item()}
            if step % cfg.train.log_every == 0:
                print(f"epoch {epoch} step {step} | "
                      f"G {last['G']:.4f} D {last['D']:.4f} "
                      f"cyc {last['cycle']:.4f} id {last['id']:.4f}")
            step += 1
            if max_steps and step >= max_steps:
                return last

        if (epoch + 1) % cfg.train.save_every == 0:
            torch.save({"g1": g1.state_dict(), "g2": g2.state_dict()},
                       os.path.join(cfg.checkpoint_dir, f"ckpt_epoch{epoch + 1}.pt"))

    torch.save({"g1": g1.state_dict(), "g2": g2.state_dict()},
               os.path.join(cfg.checkpoint_dir, "ckpt_final.pt"))
    return last


def main() -> None:
    p = argparse.ArgumentParser(description="Train CBLS-CycleGAN")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-synth", type=int, default=256)
    p.add_argument("--identity-mode", choices=["l1", "paper"], default="l1")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = Config()
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.device = args.device
    cfg.loss.identity_mode = args.identity_mode
    train(cfg, n_synth=args.n_synth)


if __name__ == "__main__":
    main()
