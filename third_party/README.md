# Third-party code

The compared backbones and UTAL as we trained and evaluated them. Each folder holds the upstream repository at the commit below with our patch from [`../baselines/patches/`](../baselines/patches) applied. Our EDSR backbone and LSO are in [`../lso/`](../lso).

| Folder | Networks | Upstream | Commit | Our patch |
|---|---|---|---|---|
| `Efficient-MIF/` | LFormer (`model/LFormer.py`), MIMO-SST (`model/MIMO_SST.py`), FeINFN (`model/FeINFN.py`) | [294coder/Efficient-MIF](https://github.com/294coder/Efficient-MIF) | `134434a` | `efficient-mif.diff` |
| `KNLNet/` | KNLConv (`model.py`) | [Evangelion09/KNLNet](https://github.com/Evangelion09/KNLNet) | `b1ed73b` | `knlnet.diff` |
| `OTIAS/` | OTIAS (`model/otias.py`) | [shangqideng/OTIAS](https://github.com/shangqideng/OTIAS) | `d4c2014` | `otias.diff` |
| `SpecSolver/` | SpecSolver (`Model/SpecSolver.py`) | [weili419/SpecSolver](https://github.com/weili419/SpecSolver) | `00d1cb2` | `specsolver.diff` |
| `S3O/` | S³O (`models/s3o_models.py`) | [GuobaPei/Selective-Spatial-Spectral-Operator](https://github.com/GuobaPei/Selective-Spatial-Spectral-Operator) | `381ff6f` | `s3o.diff` |
| `UAL/` | UTAL: fusion network (`meta-al-UTAL/ThreeBranch_3.py`), corrector (`meta-al-UTAL/function.py`) | [JiangtaoNie/UAL](https://github.com/JiangtaoNie/UAL) | `1b4fd29` | none |

[`../baselines/adapters.py`](../baselines/adapters.py) rebuilds each released checkpoint from these folders, and [`../baselines/train.sh`](../baselines/train.sh) retrains from them; [`../baselines/README.md`](../baselines/README.md) gives the commands. Run one backbone per process, since several folders share top-level package names (`model`, `utils`, `data`).

Left out because no run of ours reads them: the pretrained weights shipped upstream (OTIAS, SpecSolver), images, editor and cache files, and from Efficient-MIF its Matlab test package and a bundled copy of Vision Mamba (`model/module/vim_module_used_in_panmamba_zhouman`). Efficient-MIF keeps its compiled `PatchMergeModule` (Linux x86-64; Python 3.7–3.10 and 3.12), which its models import.

The code in each folder keeps its authors' terms. S3O carries the MIT licence; the other repositories state none.
