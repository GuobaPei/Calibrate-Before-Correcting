<div align="center">

# Calibrate Before Correcting: Test-Time Adaptation for Spatial–Spectral Fusion

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb?style=flat-square)](#citation)
[![Supplementary PDF](https://img.shields.io/badge/Supplementary-PDF-555555?style=flat-square)](supplementary.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-7fbf3f?style=flat-square)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-v1.0-555555?style=flat-square)](https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/tag/v1.0)

**Jieyuan Pei**, Honghui Xu, Haokai Ding, Xin Yan, Wei Li, Jianwei Zheng

</div>

Official PyTorch implementation of **SC-MCC**, the calibrate-then-correct interface from our AAAI 2027 paper. SC-MCC wraps any frozen spatial–spectral fusion network at test time. It calibrates a small effective degradation operator from the test captures, then corrects each prediction through that operator's matched back-projection. No network weight is updated, and no corrector is learned. The repository also releases the nine trained backbones of the paper with their training code ([`baselines/`](baselines/README.md)).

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
| `src/backbones.py` | Backbone registry: weight-free `bicubic`, the released checkpoints (`baseline`), and `checkpoint` for a network of your own |
| `src/evaluate.py` | Main entry point |
| `src/diagnostics.py` | Supplementary controls: wrong operator, hidden-scale sweep, step-size sweep, convergence, measurement-only calibration |
| `src/selftest.py` | Correctness checks that need no data |
| `experiments/` | The scripts behind supplementary Tables 2, 8 and 15: what the same objective buys on each target, operator families, LR-HSI noise |
| `configs/` | One YAML per benchmark × protocol |
| `assets/` | The CAVE/Harvard 31×3 spectral response used by the configs, and the README figures |
| `baselines/` | Running and retraining the nine backbones and the UTAL control: checkpoint adapters, the training launcher, the UTAL scripts and our patches ([README](baselines/README.md)) |
| `third_party/` | Code of the seven external backbones and of UTAL at the commits we trained from, with our patches applied ([README](third_party/README.md)) |
| `lso/` | Model and training code of our EDSR backbone and of LSO, vendored from the LSO repository (MIT) |
| `realdata/` | The ZY1-02D real-data experiment: Wald-protocol repairs and the band figures ([README](realdata/README.md)) |

No path is hard-coded: every path comes from a config file or a command-line argument.

### Where each result comes from

| Paper result | Code |
|---|---|
| Tables 1–2; supplementary Table 10 (all 36 backbone–benchmark pairs) | `src/evaluate.py` with the [released checkpoints](#checkpoints); the wrong-operator column: `src/diagnostics.py` (see the [erratum](#erratum)); the UTAL rows: `baselines/utal/` |
| Supplementary Table 2 (what to adapt at test time) | `experiments/what_to_adapt.py` |
| Supplementary Tables 3–4 (test-time cost, UTAL control) | `baselines/utal/` |
| Supplementary Tables 5–6 (supplied-Gaussian) | Frozen and corrected EDSR+adapter rows: `configs/gaussian_*.yaml` with the `gaussian_edsr_adapter_*` checkpoints; the test-time weight update row: `experiments/what_to_adapt.py`; the other methods' rows are the published numbers of the LSO paper |
| Supplementary Tables 7 and 9, Figure 1 (hidden scale, iterations, step size) | `src/diagnostics.py` ([below](#supplementary-diagnostics)) |
| Supplementary Table 8 (operator families) | `experiments/operator_families.py` |
| Supplementary Tables 13–14 and the off-grid probe of Table 12 | `src/evaluate.py` with `--set degradation.…` and `calibration.gamma_candidates` |
| Supplementary Table 15 (LR-HSI noise) | `experiments/noise.py` |
| Supplementary Table 16, Figures 3–5 (ZY1-02D) | `realdata/zy1d.py` |

Not in the repository: the scripts behind the Oracle column of Table 10, Table 11 (scene reliability) and the held-out and gate probes of Table 12; the stored predictions of the seven external backbones in Figure 2; and the figure scripts.

## Checkpoints

The [v1.0 release](https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/tag/v1.0) holds the 56 checkpoints behind the paper: the nine backbones of Tables 1–2 retrained under the composed protocol on all four benchmarks (36 files), the supplied-Gaussian EDSR+adapter (4), and UTAL's fusion network and meta-trained corrector for the UTAL control under both protocols (16). Run through `src/evaluate.py`, each of the 40 backbone checkpoints reproduces the paper's open-loop and corrected MPSNR means to within 1.4×10⁻⁴ dB; the UTAL control reproduces its open-loop row and ours to within 2×10⁻⁶ dB, and UTAL's own corrector, which a GPU does not repeat exactly, to within 0.51 dB ([details](baselines/README.md#utal-control)). [`baselines/README.md`](baselines/README.md) covers running and retraining every backbone.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.2.2, NumPy 1.26, SciPy 1.15, h5py 3.13 and PyYAML 6.0 on CPU. The trained backbones need a CUDA GPU and the packages their code in `third_party/` imports (S³O needs the mamba-ssm CUDA kernels). The paper's GPU results were produced on NVIDIA A30 (24 GB) GPUs under Ubuntu 20.04. Every operator is dense or FFT arithmetic with no custom kernels, so any PyTorch ≥ 2.0 gives the same numbers.

## Quick check (no data needed)

```bash
python -m src.selftest
```

This builds a synthetic scene, degrades it with a known operator, and checks that `D` and `Dᵀ` are adjoint, that the composed PSF is a valid kernel, that calibration recovers a hidden width, a hidden kernel and a hidden exponent, and that correction helps through the matched operator but not through a mismatched one. It runs in under a minute on a CPU and prints `9/9 checks passed`.

## Data

The paper uses the CAVE (Yasuma et al.) and Harvard (Chakrabarti & Zickler) databases in the HDF5 form released with LSO on [ModelScope](https://www.modelscope.cn/datasets/WeiLi419/Latent_Spectral_Operators_Cave_and_Harvard). Neither is redistributed here. Put the files under `data/`:

```
data/
├── cave_x4/     train_cave(with_up)x4.h5      validation_cave(with_up)x4.h5      test_cave(with_up)x4.h5
└── Harvard_x4/  train_harvard(with_up)x4.h5   validation_harvard(with_up)x4.h5   test_harvardv3(with_up)x4.h5
```

Evaluation reads only the test files (CAVE: 11 scenes, 512×512×31; Harvard: 10 scenes, 1000×1000×31) and only their `GT` and `RGB`; the ×8 configs read the same files and rebuild the capture at ×8. The test files we evaluated carry the SHA-256 values ModelScope lists (`3cf20d2f…` for CAVE, `07c92b04…` for Harvard). Another copy works too: point `data.path` at an HDF5 file with `GT (N, 31, H, W)` and `RGB (N, 3, H, W)` in [0, 1]. Training also reads the train and validation files.

**Spectral response.** `assets/IFMSR_P_N_V2_31x3.npy` is the public IFMSR `P_N_V2.mat` response (a Nikon D700 projection), transposed to 31×3; `assets/README.md` documents its source and how closely it reproduces the released HDF5 files. Use it, not the synthetic Gaussian response in `src/spectral.py`, when reproducing the γ selection. The RGB storage conversion contributes the fixed factor 65535 / (256 × 255) = 1.00390625, declared in the composed configs as `calibration.msi_forward_gain`; it is known data-format metadata, not a fitted quantity.

**Keep `regenerate: true`.** It rebuilds the low-resolution capture from ground truth with the config's own operator. A stored capture made by a different degradation (plain bicubic, say) silently changes the benchmark and moves MPSNR by several dB.

## Reproducing Tables 1–2

```bash
mkdir -p weights && curl -L -o weights/composed_edsr_cave_x4.pth \
    https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/download/v1.0/composed_edsr_cave_x4.pth
python -m src.evaluate --config configs/composed_cave_x4.yaml --device cuda \
    --set backbone.kind=baseline --set backbone.weights=weights/composed_edsr_cave_x4.pth \
    --out runs/composed_cave_x4.json
```

and likewise for `composed_cave_x8`, `composed_harvard_x4` and `composed_harvard_x8` with the matching checkpoint; [`baselines/README.md`](baselines/README.md) gives the other backbones. The `gaussian_*.yaml` configs run the supplied-Gaussian protocol (`calibration.mode: none`), which isolates matched correction.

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

**Backbones.** The configs default to the weight-free `bicubic` backbone, which exercises every code path without downloads. `kind: baseline` runs a released checkpoint. To correct a network of your own, set

```yaml
backbone:
  kind: checkpoint
  path: /path/to/backbone.pt   # TorchScript or a pickled nn.Module
```

The module is called as `model(msi, lr_hsi)` and must return a `(1, 31, H, W)` tensor in [0, 1].

**ERGAS convention.** The prefactor is held at 100/4 for both scale factors so the ×4 and ×8 columns share an axis; the textbook ×8 value is half the printed number. `src/metrics.py` documents this.

## Supplementary diagnostics

The paper's supplementary material, cited in the paper as "supplementary Table/Figure N", is [`supplementary.pdf`](supplementary.pdf).

```bash
python -m src.diagnostics --config configs/composed_cave_x4.yaml --which all \
                          --out runs/diagnostics_cave_x4.json
```

| Diagnostic | Question |
|---|---|
| `wrong_operator` | Would any smoothing do? Corrects through a deliberately mismatched isotropic Gaussian at the same iteration budget, with and without inverting the exponent (see the [erratum](#erratum)). |
| `hidden_scale` | Does calibration follow an operator that has moved? Re-estimates the width while the true width sweeps 0.75–1.5× the trained setting, and reports the share of the oracle gain recovered. |
| `alpha_sweep` | Is α tuned? Sweeps the correction step size. |
| `convergence` | MPSNR against the iteration count. |
| `measurement_only` | Is the frozen prediction needed for calibration? Selects γ by two-fold held-out measurement L1 on registered HR-MSI/LR-HSI pairs, fits one shared PSF on all scenes, and passes it to the same correction. |

Run one with, for example, `--which measurement_only`. The grid probes of the supplement are config changes: `degradation.gamma` sets the generating exponent (`--set degradation.gamma=0.63`), and the `calibration.gamma_candidates` list in the YAML file sets the grid.

### Supplementary experiments

`experiments/` holds one script for each of three more supplementary tables; each docstring lists the paper's values.

```bash
python -m experiments.what_to_adapt --config configs/gaussian_cave_x4.yaml --device cuda \
    --set backbone.kind=baseline --set backbone.weights=weights/gaussian_edsr_adapter_cave_x4.pth
python -m experiments.operator_families --config configs/gaussian_cave_x4.yaml --device cuda \
    --set backbone.kind=baseline --set backbone.weights=weights/gaussian_edsr_adapter_cave_x4.pth
python -m experiments.noise --config configs/composed_cave_x4.yaml --device cuda --snr 40 \
    --set backbone.kind=baseline --set backbone.weights=weights/composed_edsr_cave_x4.pth
```

| Script | Supplementary table | Runs |
|---|---|---|
| `what_to_adapt.py` | Table 2 (frozen, adapter update, all-weight update, MCC); the weight-update row of Tables 5–6 | the four `gaussian_*` configs; the paper's grid is `--steps 10,30,100 --lrs 5e-5,1e-4 --anchors 0.5,0` |
| `operator_families.py` | Table 8 | `gaussian_cave_x4` for the ×4 rows, `gaussian_cave_x8` for the ×8 rows |
| `noise.py` | Table 15 | the four `composed_*` configs with `--snr clean`, `40` and `30` |

Run on the released checkpoints on one A30, they give back the paper's values: Table 2 and the weight-update rows of Tables 5–6 to within 7×10⁻⁵ dB MPSNR, with SAM and ERGAS as printed; Table 15 to within 9×10⁻⁵ dB, with the same selected γ in all 12 settings; Table 8 to within 0.008 dB and 0.6 points of Rec. In Table 8 the open-loop and true-PSF scores agree to the three decimals on record, and the kernel fits move the anisotropic and motion rows slightly. The seconds per scene in Table 2 depend on the machine.

## Real data

`realdata/zy1d.py` runs the ZY1-02D experiment: both backbones, trained on simulated CAVE data, on a real satellite pair under Wald's protocol, with MCC and the two LR-only repairs, plus the band figures of the supplement. [`realdata/README.md`](realdata/README.md) lists the inputs and the expected table.

## Erratum

**Wrong-operator control.** The paper says an assumed isotropic Gaussian costs 26–30 dB (RQ4, the conclusion, and the "Wrong op." column of supplementary Table 10). That control also skipped the exponent inversion (γ = 0.6), so the number combines two errors, and the supplement's "every row therefore differs in one factor only" does not hold for this column. With the exponent inverted, the wrong PSF alone costs 9.6 dB on CAVE ×4 (released EDSR checkpoint, mean over the 11 scenes):

| CAVE ×4 | MPSNR | Change |
|:--|--:|--:|
| Open loop | 48.41 | |
| Wrong PSF, exponent inverted | 38.77 | −9.64 |
| Wrong PSF, exponent not inverted (the paper's column) | 18.87 | −29.53 |

A wrong operator still turns the gain into a loss there; the other configurations have not been rerun this way. The supplied-Gaussian controls have no exponent and are unaffected (Figure 5c, supplementary Table 8), as are all open-loop, SC-MCC and oracle numbers. `python -m src.diagnostics --which wrong_operator` reports both versions.

## Notes

- **With the `bicubic` backbone,** the estimated width comes out low and absolute MPSNR sits far below the paper's rows. Calibration fits the blur that the open-loop output still has to explain, and a bicubic output is already blurred; with a sharp output the same estimator is accurate (`src/selftest.py` recovers σ̂ = 1.9901 against a true 2.0). The correction gain remains large and positive.
- **Test-time training** (`src/ttt.py`: 10 AdamW steps at lr 5e-5, anchor weight 0.5, applied per 256-pixel tile with the weights restored after every tile; `experiments/what_to_adapt.py` runs it) needs a backbone that exposes an adapter scope; `bicubic` has none.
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

We thank the providers of the CAVE and Harvard databases, the LSO authors for the HDF5 release of both, the IFMSR authors for the spectral response, and the authors of the compared backbones for releasing their code.

## License

MIT; see [LICENSE](LICENSE). `lso/` keeps its own MIT licence (`lso/LICENSE`). The code in `third_party/` is by other authors and keeps their terms ([third_party/README.md](third_party/README.md)).
