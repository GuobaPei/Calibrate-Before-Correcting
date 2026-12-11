# Baselines and checkpoints

This folder reproduces the trained rows of the paper: the nine fusion backbones of Tables 1–2 and of the composed universality table, retrained under the composed protocol, plus the supplied-Gaussian EDSR+adapter and the UTAL control.

| Path | Contents |
|---|---|
| `setup.sh` | Clones each compared backbone at the commit we trained from and applies our patch |
| `patches/` | One patch per upstream repository: the composed-protocol data path and the training scripts we ran |
| `train.sh` | Retrains one backbone on one benchmark with the settings behind the released checkpoint |
| `make_x8.py` | Builds the ×8 training files from the ×4 files of the benchmark release |
| `adapters.py` | Rebuilds a released checkpoint and runs it through `src/evaluate.py` |
| `utal/` | The UTAL control under both protocols: training, meta-training and evaluation ([below](#utal-control)) |
| `weights.json` | Every released file: benchmark, SHA-256, parameter count, and the settings that rebuild the network |

EDSR, EDSR+adapter and LSO share one code base, vendored in `../lso/` (MIT, from the LSO repository).

## Checkpoints

All 56 files are on the [v1.0 release](https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/tag/v1.0), with `SHA256SUMS`. Each is a plain state dict:

```python
state = torch.load("composed_otias_cave_x4.pth", weights_only=True)
```

| Files | Count | Used in the paper for |
|---|---:|---|
| `composed_{edsr,lso,lformer,mimo_sst,feinfn,knlconv,otias,specsolver,s3o}_{cave,harvard}_x{4,8}.pth` | 36 | Tables 1–2 and the composed universality table |
| `gaussian_edsr_adapter_{cave,harvard}_x{4,8}.pth` | 4 | The supplied-Gaussian EDSR+adapter row |
| `composed_utal_{fusion,adaptor}_{cave,harvard}_x{4,8}.pth` | 8 | The UTAL control of Tables 1–2 and of the composed timing table |
| `gaussian_utal_{fusion,adaptor}_{cave,harvard}_x{4,8}.pth` | 8 | The supplied-Gaussian UTAL control of the appendix |

Not released: the supplied-Gaussian checkpoints of the seven external backbones, whose appendix rows were replayed from archived open-loop outputs.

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

## UTAL control

The UTAL control keeps one fusion network frozen and corrects its output two ways: with UTAL's meta-trained corrector, run on its official 40-stage schedule, and with our method. The network is UTAL's ThreeBranch_Net, trained with UTAL's own recipe. Tables 1–2 report the control under the composed protocol; the appendix reports it under the supplied-Gaussian protocol.

`setup.sh` fetches [UTAL](https://github.com/JiangtaoNie/UAL) at `1b4fd29` into `third_party/UAL`. The scripts in `utal/` import its modules unmodified. UTAL's repository states no licence, so this repository carries only our scripts.

| Script | Does |
|---|---|
| `utal/fusion_{gaussian,composed}.py` | Trains UTAL's fusion network: 300 epochs, batch 6, lr 1e-4 with UTAL's 0.7 decay every 10 epochs |
| `utal/meta_{gaussian,composed}.py` | Meta-trains UTAL's corrector (its adaptor) on the frozen network: 200 epochs, batch 16, lr 5e-5 |
| `utal/eval_{gaussian,composed}.py` | Scores the open-loop output, UTAL's corrector and ours on one benchmark |
| `utal/run.sh` | Runs all three for one protocol and benchmark |

The two protocols differ in what UTAL trains on and in our correction:

- **Supplied-Gaussian.** UTAL keeps its randomized training: blur from its kernel pool and a jittered spectral response. The protocol's Gaussian is drawn for one batch in six. Ours is MCC with the supplied Gaussian (α = 2, 320 iterations).
- **Composed.** Every batch comes from the composed operator. The capture is y = (D x)^0.6, which UTAL's affine downsampler cannot model. UTAL's fidelity term and its meta-training therefore use the capture linearized with our γ̂ = 0.6, as our method does. Ours is SC-MCC.

Score the released checkpoints, with the benchmark data as above:

```bash
bash baselines/setup.sh
for f in fusion adaptor; do
  curl -L -o weights/composed_utal_${f}_cave_x4.pth --create-dirs \
    https://github.com/GuobaPei/Calibrate-Before-Correcting/releases/download/v1.0/composed_utal_${f}_cave_x4.pth
done
python baselines/utal/eval_composed.py --bench cave_x4 \
    --fusion-ckpt weights/composed_utal_fusion_cave_x4.pth \
    --meta-ckpt weights/composed_utal_adaptor_cave_x4.pth --csv runs/utal/composed_cave_x4.csv
```

`eval_gaussian.py` takes the same arguments for the `gaussian_utal_*` files. 
UTAL's corrector takes 0.5–3.3 minutes per scene on an A30, and the Harvard runs need about 20 GB of GPU memory.

To retrain one setting, run `bash baselines/utal/run.sh composed cave_x4 0`, or the same with `gaussian`. The supplied-Gaussian ×8 runs read the ×8 training files from `make_x8.py`.

**Our check.** We ran the 16 released files through these scripts twice on NVIDIA A30 GPUs (PyTorch 2.5). Both runs reproduce the paper's open-loop row and ours to within 2×10⁻⁶ dB MPSNR, 1×10⁻⁶° SAM and 2×10⁻⁶ ERGAS. UTAL's corrector does not repeat exactly on a GPU: its 400 adaptor updates per scene back-propagate through bilinear upsampling, whose default CUDA gradient is nondeterministic. Two runs with the same inputs and seed differ by about 10⁻³ dB per scene after three stages and by up to 2.0 dB per scene after all 40. The eight means move less: they stayed within 0.51 dB of the paper's. On composed Harvard ×8, where the paper has UTAL 0.02 dB ahead of ours, the order changes from run to run.

| Protocol | Benchmark | Open loop | UTAL corrector: paper / rerun 1 / rerun 2 | Ours |
|---|---|---:|---|---:|
| Composed | CAVE ×4 | 45.677 | 46.594 / 46.479 / 46.549 | 48.311 (SC-MCC) |
| Composed | CAVE ×8 | 44.485 | 45.529 / 45.528 / 45.382 | 46.457 (SC-MCC) |
| Composed | Harvard ×4 | 46.573 | 48.069 / 48.029 / 48.091 | 48.532 (SC-MCC) |
| Composed | Harvard ×8 | 46.116 | 47.446 / 47.491 / 47.419 | 47.423 (SC-MCC) |
| Supplied-Gaussian | CAVE ×4 | 44.194 | 45.336 / 45.558 / 45.841 | 50.346 (MCC) |
| Supplied-Gaussian | CAVE ×8 | 42.505 | 44.126 / 44.224 / 44.007 | 48.215 (MCC) |
| Supplied-Gaussian | Harvard ×4 | 46.517 | 47.632 / 47.620 / 47.618 | 49.222 (MCC) |
| Supplied-Gaussian | Harvard ×8 | 45.578 | 46.875 / 46.811 / 46.737 | 48.250 (MCC) |
