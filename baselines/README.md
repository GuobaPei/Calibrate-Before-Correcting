# Baselines and checkpoints

This folder reproduces the trained rows of the paper: the nine fusion backbones of Tables 1–2 and of the composed universality table, retrained under the composed protocol, plus the supplied-Gaussian EDSR+adapter.

| Path | Contents |
|---|---|
| `setup.sh` | Clones each compared backbone at the commit we trained from and applies our patch |
| `patches/` | One patch per upstream repository: the composed-protocol data path and the training scripts we ran |
| `train.sh` | Retrains one backbone on one benchmark with the settings behind the released checkpoint |
| `make_x8.py` | Builds the ×8 training files from the ×4 files of the benchmark release |
| `adapters.py` | Rebuilds a released checkpoint and runs it through `src/evaluate.py` |
| `weights.json` | Every released file: benchmark, SHA-256, parameter count, and the settings that rebuild the network |

EDSR, EDSR+adapter and LSO share one code base, vendored in `../lso/` (MIT, from the LSO repository).

## Checkpoints

All 40 files are on the [v1.0 release](https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/tag/v1.0), with `SHA256SUMS`. Each is a plain state dict:

```python
state = torch.load("composed_otias_cave_x4.pth", weights_only=True)
```

| Files | Count | Used in the paper for |
|---|---:|---|
| `composed_{edsr,lso,lformer,mimo_sst,feinfn,knlconv,otias,specsolver,s3o}_{cave,harvard}_x{4,8}.pth` | 36 | Tables 1–2 and the composed universality table |
| `gaussian_edsr_adapter_{cave,harvard}_x{4,8}.pth` | 4 | The supplied-Gaussian EDSR+adapter row |

Not released: the supplied-Gaussian checkpoints of the seven external backbones, whose appendix rows were replayed from archived open-loop outputs, and the UTAL control of the supplement.

## Reproduce a row

1. Put the benchmark files of the LSO data release ([ModelScope](https://www.modelscope.cn/datasets/WeiLi419/Latent_Spectral_Operators_Cave_and_Harvard)) under `data/`, as in the main README. The ×8 configurations read the ×4 test files and rebuild the capture at ×8.
2. Fetch the upstream code and the checkpoint you need.
3. Run the evaluation.

```bash
bash baselines/setup.sh
mkdir -p weights && curl -L -o weights/composed_otias_cave_x4.pth \
    https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/download/v1.0/composed_otias_cave_x4.pth
python -m src.evaluate --config configs/composed_cave_x4.yaml --device cuda \
    --set backbone.kind=baseline \
    --set backbone.weights=weights/composed_otias_cave_x4.pth \
    --set backbone.repo=third_party/OTIAS
```

`backbone.repo` is `third_party/Efficient-MIF` for LFormer, MIMO-SST and FeINFN, `third_party/KNLNet`, `third_party/OTIAS`, `third_party/SpecSolver` or `third_party/S3O`; leave it out for EDSR and LSO. Run one backbone per process, since several upstream repositories share package names. The adapters keep each network's own input order and the tiling the paper used (OTIAS 64-pixel tiles, KNLConv 256, EDSR and LSO 256 with stride 128, S³O 512 on Harvard).

**Our check.** We ran this command for all 40 composed and supplied-Gaussian checkpoints (NVIDIA A30, PyTorch 2.4–2.5) and compared the means over the test scenes with the paper's runs. Open-loop MPSNR agrees to within 6×10⁻⁵ dB and corrected MPSNR to within 1.4×10⁻⁴ dB. On the composed runs, SAM agrees to within 1×10⁻⁴° and ERGAS to within 4×10⁻⁵, and calibration selects γ = 0.60 in all 36. Open-loop → corrected MPSNR (dB) from these runs:

| Checkpoint | CAVE ×4 | CAVE ×8 | Harvard ×4 | Harvard ×8 |
|:--|:-:|:-:|:-:|:-:|
| EDSR (ours) | 48.406 → 49.108 | 46.731 → 47.915 | 47.723 → 48.833 | 47.060 → 47.857 |
| LFormer | 47.282 → 48.948 | 46.126 → 47.608 | 46.675 → 48.740 | 46.016 → 47.332 |
| MIMO-SST | 47.438 → 48.389 | 46.317 → 47.272 | 47.515 → 48.621 | 46.611 → 47.524 |
| FeINFN | 47.686 → 48.793 | 46.193 → 47.457 | 47.115 → 48.523 | 46.272 → 47.332 |
| KNLConv | 48.213 → 48.939 | 46.916 → 47.882 | 47.978 → 48.779 | 47.196 → 47.841 |
| OTIAS | 47.668 → 48.803 | 46.206 → 47.385 | 47.097 → 48.521 | 46.058 → 47.237 |
| SpecSolver | 47.673 → 48.969 | 45.741 → 47.362 | 47.364 → 48.674 | 46.808 → 47.796 |
| S³O | 47.840 → 48.817 | 46.775 → 47.872 | 47.479 → 48.567 | 46.736 → 47.565 |
| LSO | 48.117 → 48.943 | 46.621 → 47.808 | 47.324 → 48.721 | 46.917 → 47.715 |
| EDSR+adapter, supplied-Gaussian | 50.561 → 51.862 | 47.556 → 49.799 | 49.022 → 49.698 | 47.678 → 48.626 |

## Retrain

```bash
bash baselines/setup.sh
python baselines/make_x8.py data          # only for the x8 benchmarks
bash baselines/train.sh otias cave_x4 0   # backbone, benchmark, GPU
```

`train.sh` covers the 36 composed runs. Every training script rebuilds its low-resolution input from ground truth with the composed operator (anisotropic Gaussian ∗ motion blur, decimation, then t^0.6), set by `LSO_REGENERATE_LRHSI=1 LSO_COMPLEX_DEGRAD=1 LSO_CX_GAMMA=0.6`. We trained with PyTorch 2.4–2.5 on single NVIDIA A30 GPUs; S³O needs the official `mamba-ssm` 2.2.2 and `causal-conv1d` 1.5.4 CUDA kernels, and LFormer, MIMO-SST and FeINFN run through `accelerate`.

| Backbone | Code | Commit | Licence of the code | Training | Released checkpoint |
|---|---|---|---|---|---|
| EDSR (ours) | `lso/` | – | MIT | 200 epochs, batch 16, lr 3e-4 | best validation PSNR |
| LSO | `lso/` | – | MIT | 200 epochs, batch 16, lr 3e-4 | best validation PSNR |
| LFormer, MIMO-SST, FeINFN | [294coder/Efficient-MIF](https://github.com/294coder/Efficient-MIF) | `134434a` | none stated | 200 epochs, batch 16, L1+SSIM | the EMA weights the trainer keeps |
| KNLConv | [Evangelion09/KNLNet](https://github.com/Evangelion09/KNLNet) | `b1ed73b` | none stated | 200 epochs, batch 8 | epoch 200 (CAVE ×8: epoch 150) |
| OTIAS | [shangqideng/OTIAS](https://github.com/shangqideng/OTIAS) | `d4c2014` | none stated | 200 epochs, batch 16, lr 1e-4 | epoch 200 |
| SpecSolver | [weili419/SpecSolver](https://github.com/weili419/SpecSolver) | `00d1cb2` | none stated | 200 epochs, batch 50, lr 2e-4 | best test-split PSNR, the upstream protocol |
| S³O | [GuobaPei/Selective-Spatial-Spectral-Operator](https://github.com/GuobaPei/Selective-Spatial-Spectral-Operator) | `381ff6f` | MIT | 200 epochs, batch 12, lr 6e-4 | best validation PSNR |

Where an upstream repository states no licence, this repository carries only our patch, which applies to that repository at the listed commit; the checkpoints are our own training runs.

The patches leave the compared networks as published, with these exceptions:

- **KNLConv** (`model.py`, `KernelNonLocalConv`): `conv1` and `conv2` keep the full channel width instead of halving it, `down_conv` receives `span` with its singleton dimension squeezed, and the block output is clamped to [−0.4, 0.4], which kept training finite.
- **OTIAS** (`model/otias.py`): a package-relative import, and coordinate grids that follow the input's device instead of `.cuda()`.
- **LFormer** (`model/LFormer.py`): the import of `get_local`, which the module uses as a decorator.
