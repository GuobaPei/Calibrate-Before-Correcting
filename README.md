<div align="center">

# Calibrate Before Correcting: Test-Time Adaptation for Spatial–Spectral Fusion

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb?style=flat-square)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-7fbf3f?style=flat-square)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Jieyuan Pei**, Honghui Xu, Haokai Ding, Xin Yan, Wei Li, Jianwei Zheng

</div>

Official PyTorch implementation of **SC-MCC**, the calibrate-then-correct interface from our AAAI 2027 paper. SC-MCC wraps any frozen spatial–spectral fusion network at test time. It calibrates a small effective degradation operator from the test captures, then corrects each prediction through that operator's matched back-projection. No network weight is updated, and no corrector is learned.

> **TL;DR.** Fusion networks never check their prediction against the low-resolution hyperspectral capture they were given; degrading a state-of-the-art prediction leaves a discrepancy worth 1–3 dB. Correcting through a mismatched operator can reverse the gain, and deployment hides the operator, so we calibrate it first: one blur kernel shared across the test captures, with the radiometric exponent picked by the high-resolution multispectral image. Under a metadata-hidden composed degradation, this raises all 36 backbone–benchmark means we measured, by +0.65 to +2.06 dB MPSNR.

<p align="center">
  <img src="assets/teaser.png" alt="Open-loop fusion, prior feedback routes, and calibrate-then-correct" width="100%"/>
</p>

<p align="center"><em>Figure 1. (a) A frozen backbone stops at its prediction. (b) Prior routes adapt the model or need the operator supplied. (c) We calibrate a shared effective operator from the test captures and fold the measurement residual back into the prediction through its matched back-projection; the corrected residual is near zero.</em></p>

## How it works

Given the frozen predictions of one backbone on a batch of test captures:

1. **Calibrate.** For each candidate exponent γ ∈ {0.5, 0.6, 0.7, 0.8}, linearize the low-resolution capture and fit one 21×21 PSF, shared by all captures, against the frozen predictions (L1 fit, 80 Adam steps; the kernel is non-negative and sums to one).
2. **Correct.** Starting from each prediction, run K = 160 projected-Landweber steps through the fitted operator and its matched adjoint (step size α = 2).
3. **Select.** Keep the γ whose corrected outputs agree best with the high-resolution multispectral image, and freeze the operator.

The same settings serve every backbone and benchmark; only the operator is calibrated, per backbone. When the operator is supplied (the supplied-Gaussian protocol), calibration and selection are skipped and K = 320.

<p align="center">
  <img src="assets/method.png" alt="Candidate-specific calibration on CAVE x4" width="60%"/>
</p>

<p align="center"><em>Figure 2. Candidate-specific calibration on CAVE ×4 (11 scenes; true γ = 0.60 on the grid). Each candidate refits the shared PSF, runs the correction, and is ranked by HR-MSI consistency. Only the error maps use ground truth.</em></p>

## Results

**Composed protocol.** An anisotropic Gaussian blur (σ = 3.0 and 1.2, rotated 30°) convolved with a motion blur (length 7 at 45°), then decimation, then the power response γ = 0.6. The method is told none of these values, and every learned backbone is retrained under this operator. MPSNR (dB), mean over the test scenes, from Tables 1–2 of the paper; SAM, ERGAS and per-scene spreads are in the paper.

| Method | CAVE ×4 | CAVE ×8 | Harvard ×4 | Harvard ×8 |
|:--|--:|--:|--:|--:|
| LFormer (2024) | 47.282 | 46.126 | 46.675 | 46.016 |
| MIMO (2024) | 47.438 | 46.317 | 47.515 | 46.611 |
| FeINFN (2024) | 47.685 | 46.193 | 47.115 | 46.272 |
| KNLConv (2024) | 48.213 | 46.916 | 47.978 | 47.196 |
| SpecSolver (2025) | 47.673 | 45.741 | 47.364 | 46.808 |
| OTIAS (2025) | 47.668 | 46.206 | 47.097 | 46.058 |
| S³O (2026) | 47.840 | 46.775 | 47.479 | 46.736 |
| LSO (2026) | 48.117 | 46.621 | 47.324 | 46.917 |
| EDSR backbone (open loop) | 48.406 | 46.731 | 47.723 | 47.060 |
| **Ours (SC-MCC)** | **49.108** | **47.915** | **48.833** | **47.857** |

**Every backbone, corrected with the same settings** (supplementary Table 10). Open-loop → corrected MPSNR (dB):

| Backbone | CAVE ×4 | CAVE ×8 | Harvard ×4 | Harvard ×8 |
|:--|:-:|:-:|:-:|:-:|
| EDSR (ours) | 48.41 → 49.11 (+0.70) | 46.73 → 47.92 (+1.18) | 47.72 → 48.83 (+1.11) | 47.06 → 47.86 (+0.80) |
| LFormer | 47.28 → 48.95 (+1.67) | 46.13 → 47.61 (+1.48) | 46.67 → 48.74 (+2.06) | 46.02 → 47.33 (+1.32) |
| MIMO | 47.44 → 48.39 (+0.95) | 46.32 → 47.27 (+0.96) | 47.52 → 48.62 (+1.11) | 46.61 → 47.52 (+0.91) |
| FeINFN | 47.69 → 48.79 (+1.11) | 46.19 → 47.46 (+1.26) | 47.11 → 48.52 (+1.41) | 46.27 → 47.33 (+1.06) |
| KNLConv | 48.21 → 48.94 (+0.73) | 46.92 → 47.88 (+0.97) | 47.98 → 48.78 (+0.80) | 47.20 → 47.84 (+0.65) |
| OTIAS | 47.67 → 48.80 (+1.14) | 46.21 → 47.39 (+1.18) | 47.10 → 48.52 (+1.42) | 46.06 → 47.24 (+1.18) |
| SpecSolver | 47.67 → 48.97 (+1.30) | 45.74 → 47.36 (+1.62) | 47.36 → 48.67 (+1.31) | 46.81 → 47.80 (+0.99) |
| S³O | 47.84 → 48.82 (+0.98) | 46.78 → 47.87 (+1.10) | 47.48 → 48.57 (+1.09) | 46.74 → 47.57 (+0.83) |
| LSO (2026) | 48.12 → 48.94 (+0.83) | 46.62 → 47.81 (+1.19) | 47.32 → 48.72 (+1.40) | 46.92 → 47.72 (+0.80) |

With every backbone corrected alike, calibrated EDSR still ranks first on all four benchmarks. The gain is a dataset-level result: when calibration misestimates the operator, individual scenes can lose (9 of the 42 scene–scale cases for EDSR), while correcting through the true operator improves all 42.

## Repository

| Path | Contents |
|---|---|
| `src/operators.py` | Degradation operators `D` and their adjoints `Dᵀ` (isotropic and anisotropic Gaussian, motion, composed), `psf2otf`, an adjoint self-check |
| `src/spectral.py` | Spectral response `R` (HSI → MSI) and its adjoint |
| `src/calibrate.py` | **Calibration.** Gaussian-width, free-kernel and low-rank kernel fits shared across captures; the post-correction γ selector; the measurement-only control |
| `src/correct.py` | **Correction.** Measurement-consistency correction (MCC): projected Landweber through the matched adjoint |
| `src/ttt.py` | Test-time training on the same residual (the weight-space control) |
| `src/metrics.py` | MPSNR, SAM, ERGAS |
| `src/data.py` | HDF5 benchmark loading; rebuilds the low-resolution capture from ground truth with the config's operator |
| `src/backbones.py` | Backbone registry: weight-free `bicubic`, and `checkpoint` |
| `src/evaluate.py` | Main entry point |
| `src/diagnostics.py` | Supplementary controls: wrong operator, hidden-scale sweep, step-size sweep, convergence, measurement-only calibration |
| `src/selftest.py` | Correctness checks that need no data |
| `configs/` | One YAML per benchmark × protocol |
| `assets/` | The CAVE/Harvard 31×3 spectral response used by the configs, and the README figures |

No path is hard-coded: every path comes from a config file or a command-line argument.

**Coming next.** The EDSR fusion backbone with its training script, the composed-protocol retraining scripts for the eight compared backbones, and all trained checkpoints will be added to this repository and its Releases page.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.2.2, NumPy 1.26, SciPy 1.15, h5py 3.13 and PyYAML 6.0 on CPU. The paper's GPU results were produced on NVIDIA A30 (24 GB) GPUs under Ubuntu 20.04. Every operator is dense or FFT arithmetic with no custom kernels, so any PyTorch ≥ 2.0 gives the same numbers.

## Quick check (no data needed)

```bash
python -m src.selftest
```

This builds a synthetic scene, degrades it with a known operator, and checks that `D` and `Dᵀ` are adjoint, that the composed PSF is a valid kernel, that calibration recovers a hidden width, a hidden kernel and a hidden exponent, and that correction helps through the matched operator but not through a mismatched one. It runs in under a minute on a CPU and prints `9/9 checks passed`.

## Data

The paper uses two public benchmarks. Neither is redistributed here; download them from their providers:

| Benchmark | Source | Test split |
|---|---|---|
| CAVE | Columbia multispectral image database (Yasuma et al.), `www1.cs.columbia.edu/CAVE/databases/multispectral/` | 11 scenes, 512×512×31 |
| Harvard | Harvard real-world hyperspectral images (Chakrabarti & Zickler), `vision.seas.harvard.edu/hyperspec/` | 10 scenes, 1000×1000×31 |

Convert each test split into one HDF5 file with these datasets:

```
GT     (N, 31, H, W)        ground-truth cube, float in [0, 1]
RGB    (N,  3, H, W)        high-resolution MSI synthesized from GT with the spectral response below
LRHSI  (N, 31, H/r, W/r)    optional; rebuilt from GT by default
```

and point the config at it:

```yaml
data:
  path: ../data/cave_x4/test_cave_x4.h5
  regenerate: true
spectral_response:
  path: ../assets/IFMSR_P_N_V2_31x3.npy
```

**Spectral response.** `assets/IFMSR_P_N_V2_31x3.npy` is the public IFMSR `P_N_V2.mat` response (a Nikon D700 projection), transposed to 31×3; `assets/README.md` documents its source and how closely it reproduces the released HDF5 files. Use it, not the synthetic Gaussian response in `src/spectral.py`, when reproducing the γ selection. The RGB storage conversion contributes the fixed factor 65535 / (256 × 255) = 1.00390625, declared in the composed configs as `calibration.msi_forward_gain`; it is known data-format metadata, not a fitted quantity.

**Keep `regenerate: true`.** It rebuilds the low-resolution capture from ground truth with the config's own operator. A stored capture made by a different degradation (plain bicubic, say) silently changes the benchmark and moves MPSNR by several dB.

## Reproducing Tables 1–2

```bash
python -m src.evaluate --config configs/composed_cave_x4.yaml \
                       --device cuda --out runs/composed_cave_x4.json
```

and likewise for `composed_cave_x8`, `composed_harvard_x4` and `composed_harvard_x8`. The `gaussian_*.yaml` configs run the supplied-Gaussian protocol (`calibration.mode: none`), which isolates matched correction.

Fixed settings, identical for every backbone and benchmark:

| | Composed | Supplied-Gaussian |
|---|---|---|
| Correction step size α | 2.0 | 2.0 |
| Correction iterations K | 160 | 320 |
| Kernel | 21×21, fitted | supplied Gaussian |
| Kernel fit | Adam, lr 0.1, 80 steps, shared across captures | — |
| γ candidates | 0.5, 0.6, 0.7, 0.8 | — |
| γ selector | L1 between the corrected output's MSI projection and the HR-MSI | — |

Target values for the calibrated EDSR, mean over the test scenes (Tables 1–2):

| Benchmark | MPSNR ↑ | SAM ↓ | ERGAS ↓ | Open-loop EDSR MPSNR |
|:--|--:|--:|--:|--:|
| CAVE ×4 | 49.108 | 2.712 | 1.295 | 48.406 |
| CAVE ×8 | 47.915 | 3.132 | 1.649 | 46.731 |
| Harvard ×4 | 48.833 | 2.149 | 1.681 | 47.723 |
| Harvard ×8 | 47.857 | 2.437 | 1.939 | 47.060 |

**Backbones.** The weight-free `bicubic` backbone exercises every code path without downloads. To correct a trained network, set

```yaml
backbone:
  kind: checkpoint
  path: /path/to/backbone.pt   # TorchScript or a pickled nn.Module
```

The module is called as `model(msi, lr_hsi)` and must return a `(1, 31, H, W)` tensor in [0, 1].

**ERGAS convention.** The prefactor is held at 100/4 for both scale factors so the ×4 and ×8 columns share an axis; the textbook ×8 value is half the printed number. `src/metrics.py` documents this.

## Supplementary diagnostics

```bash
python -m src.diagnostics --config configs/composed_cave_x4.yaml --which all \
                          --out runs/diagnostics_cave_x4.json
```

| Diagnostic | Question |
|---|---|
| `wrong_operator` | Would any smoothing do? Corrects through a deliberately mismatched isotropic Gaussian at the same iteration budget. |
| `hidden_scale` | Does calibration follow an operator that has moved? Re-estimates the width while the true width sweeps 0.75–1.5× the trained setting, and reports the share of the oracle gain recovered. |
| `alpha_sweep` | Is α tuned? Sweeps the correction step size. |
| `convergence` | MPSNR against the iteration count. |
| `measurement_only` | Is the frozen prediction needed for calibration? Selects γ by two-fold held-out measurement L1 on registered HR-MSI/LR-HSI pairs, fits one shared PSF on all scenes, and passes it to the same correction. |

Run one with, for example, `--which measurement_only`.

## Notes

- **With the `bicubic` backbone,** the estimated width comes out low and absolute MPSNR sits far below the paper's rows. Calibration fits the blur that the open-loop output still has to explain, and a bicubic output is already blurred; with a sharp output the same estimator is accurate (`src/selftest.py` recovers σ̂ = 1.9901 against a true 2.0). The correction gain remains large and positive.
- **Test-time training** (`src/ttt.py`: 10 AdamW steps at lr 5e-5, anchor weight 0.5, weights restored after every scene) needs a backbone that exposes an adapter scope; `bicubic` has none.
- **Determinism.** Seeds are fixed in the configs, the operators are FFT arithmetic, and calibration starts from a uniform kernel, so repeated runs give identical numbers.

## Citation

```bibtex
@inproceedings{pei2027calibrate,
  title     = {Calibrate Before Correcting: Test-Time Adaptation for Spatial--Spectral Fusion},
  author    = {Pei, Jieyuan and Xu, Honghui and Ding, Haokai and Yan, Xin and Li, Wei and Zheng, Jianwei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the providers of the CAVE and Harvard databases, the IFMSR authors for the spectral response, and the authors of the compared backbones for releasing their code.

## License

MIT; see [LICENSE](LICENSE).
