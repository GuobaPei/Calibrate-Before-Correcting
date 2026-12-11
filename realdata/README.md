# Real-data experiment (ZY1-02D)

`zy1d.py` reproduces the real-data paragraph of Section 5, its supplementary table (deployable repairs under Wald's protocol), and the three band figures of the supplement.

## Inputs

| Input | Where to get it |
|---|---|
| ZY1-02D pair: `hs_last.npy` (76 bands, 30 m) and `ms_last.npy` (8 bands, 10 m) | The real HSI–MSI–PAN dataset of Li ([arXiv:2407.02387](https://arxiv.org/abs/2407.02387)), folder `real_ziyuan_dataset/hyperspectral_multispectral`. We downloaded it from this [Google Drive folder](https://drive.google.com/drive/folders/1oy2NaGmW-7MVZE5r42q3Zi_qUjcFHMDH). |
| Our backbone | `gaussian_edsr_adapter_cave_x4.pth` from the [v1.0 release](https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/tag/v1.0) |
| LSO | The CAVE ×4 checkpoint of the [LSO release](https://github.com/weili419/LSO): `checkpoints/cave/lso_x4_cave_x4_202601210644/model_best.pth.tar` |

Both checkpoints are the files the paper used, and the script reports whether your crop matches the paper's. Both backbones were trained at ×4 on simulated CAVE data and run here unchanged at ×3.

## Run

```bash
pip install opencv-python-headless matplotlib
python realdata/zy1d.py --data path/to/hyperspectral_multispectral \
    --ours weights/gaussian_edsr_adapter_cave_x4.pth \
    --lso path/to/LSO/checkpoints/cave/lso_x4_cave_x4_202601210644/model_best.pth.tar \
    --out runs/zy1d
```

It takes about a minute on a GPU and writes `wald_metrics.csv`, `real_msi_bands.png`, `real_hsi_bands.png` and `real_recon_bands.png`.

## What it does

The script crops a 180×180 window of the 30 m HSI (its first 31 bands) and the matching 540×540 window of the 10 m MSI (bands 3, 2, 1), and divides each cube by its 99th percentile.

**Wald's protocol.** The 30 m HSI crop is the reference. A declared Gaussian blur (σ = 1.5) and stride 3 degrade it to a 60 m LR-HSI and the MSI to 30 m. Each backbone's output is corrected by MCC through that operator (α = 2, K = 320), alone and after two fits that use only the LR-HSI: a per-band gain and offset (radiometric calibration), and the integer shift within ±3 pixels whose projection best matches the LR-HSI (sampling-phase calibration). The reference enters only the final metrics.

**Native pair.** Bicubic, LSO and our open-loop backbone at ×3 on the original crops. No reference exists at 10 m, so these outputs appear only in the band figures.

## Result

MPSNR / SAM / ERGAS under Wald's protocol, from this script (the supplementary table):

| Setting | LSO | Ours | LR residual (Ours) |
|:--|:-:|:-:|:-:|
| Open loop | 21.58 / 4.93 / 6.35 | 21.15 / 5.59 / 6.78 | 4.9e-02 |
| + MCC | 27.05 / 1.32 / 3.33 | 27.02 / 1.23 / 3.35 | 7.8e-05 |
| + radiometric calibration | 27.63 / 1.18 / 3.13 | 27.67 / 1.10 / 3.13 | 7.1e-05 |
| + sampling-phase calibration | 28.83 / 1.10 / 2.68 | 28.76 / 0.97 / 2.70 | 4.6e-05 |
| + both | 29.28 / 0.97 / 2.55 | 29.29 / 0.85 / 2.55 | 4.1e-05 |

Every value matches the paper's run to within 2×10⁻⁶ dB MPSNR and 3×10⁻⁵° SAM (NVIDIA A30, PyTorch 2.5).
