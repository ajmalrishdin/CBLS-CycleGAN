# CBLS-CycleGAN — CNN-BiLSTM CycleGAN for Fetal ECG Extraction

A PyTorch implementation of the model from:

> Yang, Y.; Chen, L.; Wu, S. **Enhancing Fetal Electrocardiogram Signal
> Extraction Accuracy through a CycleGAN Utilizing Combined CNN-BiLSTM
> Architecture.** *Sensors* 2024, 24, 2948.
> https://doi.org/10.3390/s24092948

The model extracts the **fetal ECG (FECG)** from a non-invasive **abdominal ECG
(AECG)** — which is dominated by the maternal ECG plus noise — using an
unpaired CycleGAN whose generator combines a CNN (spatial/morphological
features) with a BiLSTM (temporal dependencies), and a PatchGAN discriminator.

This repo is **self-contained and runnable today**: it ships a synthetic
AECG/FECG generator so you can train, evaluate, and smoke-test with zero
downloads, plus a loader path for the real PhysioNet databases the paper uses.

## Quick start

```bash
pip install -r requirements.txt

python smoke_test.py                         # ~30s on CPU: shapes, preproc, metrics, training
python train.py --epochs 5 --n-synth 256     # train on synthetic data
python evaluate.py --checkpoint checkpoints/ckpt_final.pt
```

`smoke_test.py` is the fastest way to confirm the install is sane — it checks
generator/discriminator shapes against the paper's figures, runs the
preprocessing chain, exercises every metric, and runs a few training steps.

## Files

| File | Role | Paper section |
|------|------|---------------|
| `config.py` | All hyperparameters as dataclasses | Table 3 |
| `preprocessing.py` | Baseline removal, notch, impulse removal, whitening, segmentation | 3.2.1, eqs. 1-3 |
| `data.py` | Synthetic dataset + optional `wfdb` real-data loader | 3.1 |
| `models/generator.py` | CNN-BiLSTM generator | 3.2.2, Figs. 3-4 |
| `models/discriminator.py` | PatchGAN discriminator | 3.2.2, Fig. 7 |
| `losses.py` | Adversarial, cycle, identity/morphology losses | eqs. 4-10 |
| `metrics.py` | MSE/MAE/R²/SNR + FQRS Se/PPV/ACC/F1 | 3.4, eqs. 12-19 |
| `train.py` | CycleGAN training loop (2 generators, 2 discriminators) | 3.3 |
| `evaluate.py` | Load a checkpoint and report metrics | 4 |
| `smoke_test.py` | End-to-end self-check on synthetic data | — |

## Architecture (as implemented)

**Generator — CNN-BiLSTM** (input `(B, 1, 1024)`):

1. 3 conv blocks `Conv1d → BatchNorm → LeakyReLU → MaxPool`, channels
   `1→64→128→256`, each block halving length (`1024→512→256→128`).
2. `Dropout(0.5)`.
3. BiLSTM reads the `128`-step, `256`-channel feature map as a sequence and
   models temporal dependencies.
4. A fully connected head reconstructs the FECG at the original length `1024`.

**Discriminator — PatchGAN** (matches Fig. 7 exactly): kernel 2, stride 2,
`LeakyReLU(0.2)`, channels `64→128→256→512→1024`, then a stride-1 conv to a
`(B, 1, 31)` patch-logit map so the adversarial signal targets local detail.

**Losses** (eq. 9): `L = λ·L_cycle + L_GAN(G1,Dy) + L_GAN(G2,Dx) + L_id(G1) + L_id(G2)`
- cycle consistency — L1 (eq. 4)
- adversarial — vanilla log loss (eqs. 5-6); LSGAN selectable
- identity — see note below (eqs. 7-8)

**Training** (Table 3): Adam, lr `1e-4`, β=(0.9, 0.999), 80 epochs; signals
resampled to 500 Hz and segmented into 1024-sample windows (24-sample overlap).

## Where the paper is ambiguous (and what I chose)

- **Generator "Dense(1024)" / three parallel CNN streams (Figs. 3-4)** are
  schematic. I use the standard, clean CNN→LSTM contract — the conv feature map
  is fed directly to the BiLSTM as a sequence, and the dense layer is the final
  reconstruction head. This preserves the intent (CNN spatial → BiLSTM temporal
  → FC reconstruction) without inventing unstated dimensions.
- **Identity loss (eqs. 7-8)** is unusual: it compares the *generated* FECG to a
  *reference* FECG via PSD correlation, waveform correlation, and a normalized
  power term — i.e. it needs paired ground truth and is really a morphology
  loss. As printed it is numerically unstable (divides by near-zero spectral
  bins). I implement it faithfully but with two guards: the correlation-ratio
  denominator is floored in magnitude, and the normalized-difference term uses
  *total* signal power per segment (the paper's "*p* is the target signal
  power"). It is available via `--identity-mode paper`. The **default is the
  classic unpaired CycleGAN identity** (`G(y)≈y`, L1), which is stable and lets
  the model train without paired references.
- **Unspecified hyperparameters** — batch size, BiLSTM hidden size, the cycle
  weight λ, and the identity weight — use conventional CycleGAN defaults,
  flagged with comments in `config.py`.

## Reproducing the paper on real data

The paper trains on **ADFECGDB**, **NIFECGDB / B1-B2**, and **FECGSYN**. To go
from this scaffold to full reproduction:

1. `pip install wfdb` and download the records (e.g.
   https://physionet.org/content/adfecgdb/).
2. Build a dataset: for each record, `data.load_wfdb_record(...)` →
   `preprocessing.preprocess(...)` per channel → `preprocessing.segment(...)`
   into 1024-sample windows. Treat AECG segments as domain A and reference
   (scalp/synthetic) FECG segments as domain B.
3. Replace `SyntheticFECGDataset` in `train.py` with that dataset (keep the
   `collate` contract: `aecg`, `fecg_unpaired`, `fecg_paired`, `peaks`).
4. Train for 80 epochs (Table 3). Evaluate with `evaluate.py`, feeding the
   database's annotated FQRS peak indices to the detection metrics.

Paper targets to aim for (ADFECGDB): MSE 0.019, MAE 0.006, R² 98.01;
FQRS Se 99.34% / PPV 99.31% / F1 99.33%.

> Note: the synthetic generator exists to validate the implementation, not to
> reproduce clinical accuracy — its "FECG" is a toy Gaussian-pulse waveform.
> Expect meaningful metrics only on the real databases.
