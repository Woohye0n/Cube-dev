# Cube-VL

Cube-VL is a 3D CT / MRI vision-language model: the Cube encoder feeds Qwen3.5-4B through two connectors. This
package holds the model code, a loader for the safetensors release, greedy generation and a command-line test.

## Requirements

- python 3.10, torch 2.x, transformers 5.14.1 (Qwen3.5), dynamic_network_architectures (with timm, einops),
  safetensors, nibabel, numpy.
- The base model **Qwen/Qwen3.5-4B at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a** (a hub id or a local
  snapshot): its config, tokenizer, chat template and processor. Its weights are all replaced by the release's. The hub
  id `Qwen/Qwen3.5-4B` is loaded at this revision (`model.QWEN35_REVISION`); a local snapshot is used as given.
- The release folder: `model-0000k-of-00009.safetensors`, `model.safetensors.index.json`, `cube_vl_args.json`.
- GPU: flash-linear-attention 0.6.0 for the Gated DeltaNet kernels (without it transformers runs its slower torch
  code). CPU: use an environment without flash-linear-attention.

## Command line

From `Cube/` (the packages are imported by folder name):

```bash
cd /path/to/Cube

# GPU, bf16
PYTHONPATH=. python -m cube_vl.simple_test --release /path/to/cube_vl --base-model /path/to/Qwen3.5-4B \
    --ct /path/to/ct.nii.gz --device cuda --max-new-tokens 896

# CPU, 16 threads
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 PYTHONPATH=. python -m cube_vl.simple_test \
    --release /path/to/cube_vl --base-model /path/to/Qwen3.5-4B --ct /path/to/ct.nii.gz --threads 16 --max-new-tokens 64

# another instruction
PYTHONPATH=. python -m cube_vl.simple_test --release /path/to/cube_vl --base-model /path/to/Qwen3.5-4B --ct chest.nii.gz \
    --prompt "Write the radiology report for this chest CT, then list the abnormalities you found between <answer> and </answer>."
```

Options: `--release` (the release folder), `--base-model` (default: `cube_vl_args.json`'s `model_id`, the hub id
`Qwen/Qwen3.5-4B`), `--ct` (a CT or MRI NIfTI), `--prompt` (default: `Describe the abdomen findings on this CT.`),
`--max-new-tokens` (256), `--device` (cuda if available, else cpu), `--dtype` (bf16 | fp32), `--threads`.

## Python

```python
import torch
from cube_vl import Generator, layout_of, load_cube_vl, load_volume, read_args

release = "/path/to/cube_vl"
device = torch.device("cuda")
model, processor, info = load_cube_vl(release, base_model="/path/to/Qwen3.5-4B", device=device, dtype=torch.bfloat16)
vol, g2w, layout = load_volume("ct.nii.gz", *layout_of(read_args(release)))   # [1, 256, 256, 256] bf16, [4, 4], layout
G = Generator(model, processor, device)                 # one Generator per model
G.cache.encode(model, vol, g2w, layout, device)         # the vision embeddings, once per volume
text, n_new, n_image_tokens, n_input_tokens = G(
    [{"role": "user", "content": "<image>\nDescribe the chest findings on this CT."}], layout, vol, g2w, 896)
```

Several prompts on one volume reuse the cached embeddings. An MR study (several series in one prompt): pass lists of
volumes ([n, 1, 256, 256, 256]), maps and layouts, `image_labels=[study_image_label(v) ...]` and the user text of
`data.study_prompt` (each series is then shown after its label, e.g. "T1-weighted (sagittal):").

## Prompts

The user text after the image (user turn = `<image>\n` + this):

| task | instruction |
|---|---|
| CT findings by region | `Describe the {chest, abdomen, pelvis} findings on this CT.` |
| chest CT report + abnormality list | `Write the radiology report for this chest CT, then list the abnormalities you found between <answer> and </answer>.` (+ optional `Patient: ...` / `Acquisition: ...` lines) |
| yes / no question | `Is there {finding} in this chest CT? Answer yes or no.` (or `..., then state the finding in one short sentence.`) |
| abdominal CT report | `Write the radiology report for this abdominal CT.` (+ optional `Patient:` / `Acquisition:` lines) |
| CT pulmonary angiogram impression | `Summarise the impression for this CT pulmonary angiogram.` (+ optional `Study:` / `Acquisition:` lines) |
| multiple choice | the question, the options `A. ...` to `D. ...`, then `Answer with ONLY the single letter (A, B, C, or D).` |
| brain MRI study report + abnormality list | `Write the radiology report for this brain MRI study, then list the abnormalities you found between <answer> and </answer>.` (+ `Patient:` / `Acquisition (<sequence>):` lines; `data.study_prompt`) |

## Inputs and outputs

- `.nii` / `.nii.gz` with a valid affine (CT in HU), any orientation and size.
- Each volume becomes a thumbnail (64 tokens) plus up to 32 tiles of 160^3 at 2 mm, one token per 32 mm cell inside
  the scan: 64 + M visual tokens. A volume whose foreground needs more than 32 tiles
  (ceil(S / 320 mm) x ceil(R / 320 mm) x ceil(A / 320 mm) > 32) raises `ValueError`.
- Decoding is greedy and stops at `<|im_end|>` or `<|endoftext|>`.

## Files

| file | content |
|---|---|
| `model.py` | layout planning (`plan_layout`), resampling, the connectors, `build_primus_encoder`, `Vision3D`, M-RoPE ids, `build_qwen35_3d`, `set_volume_context` |
| `data.py` | `load_volume` (NIfTI -> volume, g2w, layout), `layout_of`, `vision_kw`, the MR study prompt helpers, `ChatCollator` / `Qwen35Collator` |
| `generate.py` | `VisionCache` (vision once per volume) and `Generator` (greedy) |
| `load.py` | `load_cube_vl(release_dir, base_model, encoder, device, dtype)`, `read_args` |
| `simple_test.py` | one NIfTI + one instruction -> text, with the layout and timings |
