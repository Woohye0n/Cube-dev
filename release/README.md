# Cube

Code for **Cube**, a 3D CT / MRI image encoder (Primus-M ViT, 144.1M parameters), and **Cube-VL**, a 3D CT / MRI
vision-language model built on Cube and Qwen3.5-4B. Run from this folder with `PYTHONPATH=.`.

| folder | contents | details |
|---|---|---|
| `cube/` | the encoder (`build_cube_encoder`), the I-JEPA model (`build_cube_jepa`) and the CT / MRI preprocessing (`preprocess.cube_input`, `preprocess.cube_vl_input`) | |
| `degradation/` | CT / MRI degradation synthesis: slice thickness, MRI motion, B0, B1, Gibbs ringing, CT metal, CT low dose, CT motion | `degradation/README.md` |
| `cube_vl/` | the Cube-VL model, a loader for its safetensors release, greedy generation and a command-line test | `cube_vl/README.md` |

## Installation

```bash
pip install -r requirements.txt   # flash-linear-attention 0.6.0 as well for Cube-VL on GPU (see requirements.txt)
```

## Weights

| model | files |
|---|---|
| Cube | `cube_encoder.safetensors` (a torch `.pt` state dict with the same tensors also works) |
| Cube-VL | one folder with `model-0000k-of-00009.safetensors`, `model.safetensors.index.json` and `cube_vl_args.json`, plus the base model Qwen/Qwen3.5-4B |

## Quick start

```python
import torch
from cube import build_cube_encoder
from cube.preprocess import cube_input

encoder = build_cube_encoder("cube_encoder.safetensors").eval()
x = cube_input("ct_or_mri.nii.gz")            # [1, 1, 160, 160, 160]: RAS+, 2 mm, (S, R, A), values in [0, 1]
with torch.no_grad():
    tokens = encoder(x)                        # [1, 8000, 864]: one token per 8^3 patch
```

```python
import degradation as dg
y = dg.synthesize(volume, "mri_gibbs", seed=0) # volume: [D, H, W] in [0, 1] on a 2 mm grid
```

```bash
# Cube-VL on one CT with a short instruction (GPU if available)
PYTHONPATH=. python -m cube_vl.simple_test --release /path/to/cube_vl --base-model /path/to/Qwen3.5-4B --ct /path/to/ct.nii.gz
```

```bash
# the model input of one NIfTI, saved as a torch file
PYTHONPATH=. python -m cube.preprocess scan.nii.gz --out scan_cube.pt
```

## Input convention

Every volume is reformatted to RAS+ at 2 mm isotropic and centre cropped / padded to 160^3; CT is floored at
-1,024 HU, and each volume's 0.5 / 99.5 percentiles are mapped to [0, 1] (CT and MRI alike). `cube.preprocess` does
all of this from a NIfTI file.

## Intended use

Cube and Cube-VL are research models. They are not medical devices and must not be used for clinical diagnosis,
treatment or patient care; Cube-VL's reports and answers can be wrong.

## License

- **Code**: Apache License 2.0 (`LICENSE`).
- **Weights** (Cube and Cube-VL): **CC BY-NC-SA 4.0**, non-commercial research use only. The weights were trained on
  datasets released under non-commercial terms, and their use must also follow the terms of those datasets.
  - Cube: CT-RATE, AbdomenAtlas 3.0, MR-RATE, OpenMind.
  - Cube-VL: Cube plus Qwen/Qwen3.5-4B, fine-tuned on CT-RATE, RadGenome-ChestCT, 3D-RAD, MR-RATE, INSPECT, Merlin,
    AMOS-MM, PETWB-REP, DeepTumorVQA and AbdomenAtlas 3.0.
