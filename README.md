# Cube-repro (private)

Everything needed to retrain **Cube** (the 3D CT / MRI encoder) and **Cube-VL** (Qwen3.5-4B with Cube as its vision
tower), and to rerun the Cube-VL benchmarks. Raw data and weights are kept elsewhere (see Data and Weights). The public
release is `release/`.

## History

- Assembled on 2026-11-20 from the earlier working repository (its committed history up to 7f47a3c is on the user's
  GitHub; the working tree was deleted from this server on 2026-11-25) and from the public Cube repository (commit
  0e5af99). Most of `finetune/cube_vl`, `scripts/data`, `scripts/eval`, `scripts/release`, the
  `run_*.sh` launchers and `cube/models/vit_jepa.py` were never committed there.
- Completed on 2026-11-24 so that nothing needed for reproduction stayed only in the old repository (every `.py` / `.sh`
  / split file outside its checkpoints, data, logs, W&B and result folders has a copy here):
  - `finetune/segmentation/`, `finetune/classification/`, `finetune/README.md`: the downstream fine-tuning, restored on
    11/22 from git's dangling blobs (the 11/20 07:57 snapshot of the 11/14 refactor; every module imports, CPU and GPU
    smoke tests pass). The lost `segmentation/splits/{lits,lung,hvs}.json` were regenerated from
    `finetune/data/msd_{liver,lung,hepaticvessel}_niftimanifest_{train,val,test}.json` (the seeded ~80/10/10 split of
    MSD imagesTr; MSD has no labeled test set); their test lists reproduce the 11/17 overlap check with AbdomenAtlas 3.0.
  - the generic-degradation baseline (11/22): `cube/data/generic_degradation.py`, `--generic-degradation` in
    `cube/training/jepa_train.py`, `GENERIC_DEGRADATION=1` in `run_cube_pretrain.sh`.
  - `run_downstream.sh` and `finetune/summarize.py` (the downstream table and ROOD-MRI severities of any encoder),
    `runs/vanilla_ijepa_1ep/`, `runs/generic_1ep/` (pretraining records), repository-relative roots in the scripts.
- 2026-11-25: renamed to Cube throughout: the library `cube/`, the environment variables `CUBE_*`, the node-local
  folders `/tmp/cube_*`, and every absolute path under this repository's root `/home/jovyan/data-1/woohyeon/Cube-repro/`.
  The paths and names in the `runs/` records and in the metadata bundle were rewritten the same way, so they show this
  layout rather than the one the runs used.
- 2026-11-25: the test-best checkpoint selection and the per-evaluation test scoring were removed from the fine-tuning:
  validation picks `best.pt`, and the test is scored once at the end on it.

## Layout

| path | contents |
|---|---|
| `cube/` | library: `models/vit_jepa.py` (Cube's encoder), `data/` (degradation synthesis, loaders, INSPECT geometry; `generic_degradation.py` = the generic baseline's noise / blur / low resolution), `training/v2/jepa_clinical.py` (I-JEPA pretraining), `vlm/` (Cube-VL's vision path) |
| `finetune/segmentation/`, `finetune/classification/` | downstream fine-tuning of an encoder: `tasks.py`, `prepare.py` (caches), `train.py`, `segmentation/rood.py` (ROOD-MRI's 55 degraded sets); `finetune/README.md` |
| `finetune/summarize.py`, `run_downstream.sh` | the downstream table + ROOD-MRI severities of one encoder, and its summary |
| `finetune/cube_vl/` | Cube-VL training (`train.py`: align and SFT), GRPO (`grpo.py`), evaluation (`eval.py`) |
| `finetune/vlm/` | VLM datasets, manifest builder (`build_manifests.py`), CT-RATE labeler, scorers |
| `finetune/data/*.json` | split manifests of the downstream tasks (also read by the pretraining-corpus builders) |
| `scripts/data/` | dataset preparation, pretraining manifests, the CT degradation cache, layout cost tables, `rebase_paths.py` |
| `scripts/eval/`, `scripts/release/` | benchmark scorers (RadEval, GREEN, METEOR, AMOS-MM, SGMRI judge); encoder and Hugging Face exports |
| `run_*.sh` | launchers; each header documents its recipe and environment variables |
| `datasets/geometry/`, `datasets/INSPECT/series_zdepth.json` | small geometry records the loaders read |
| `runs/` | records of the released runs and of the two 1-epoch baselines' pretraining (`vanilla_ijepa_1ep`, `generic_1ep`) |
| `env/` | `pip freeze` of the two training environments |
| `release/` | the public Cube repository: `cube`, `cube_vl`, `degradation` |

Run everything from the repository root (the launchers set `PYTHONPATH` to it), so `cube` is this library, not the
public package `release/cube`.

## Environments

Trained on 8x NVIDIA B200 (driver 580.95.05), torch 2.14.0+cu130.

- `env/woo.txt` (python 3.10): pretraining, scoring.
- `env/qwen35.txt`: the same plus flash-linear-attention 0.6.0; Cube-VL training and inference.

Both pin `transformers==5.14.1`. It was first installed editable from a vendored copy whose code equals the PyPI 5.14.1
wheel; since 2026-11-25 `woo` holds a regular install built from that copy, so `pip install transformers==5.14.1` gives
the same code elsewhere. `env/` does not cover the scorer environments, which were not on disk on 2026-11-20: RadEval
2.2.1 (python 3.11), vLLM 0.33 for GREEN and the SGMRI judge (Qwen3.8-27B; the launchers expect it in
`/tmp/cube_vllm`), and Java for METEOR (`/tmp/cube_java`).

The launchers hard-code this server's paths (`PYB` = the environment's `bin`, `MODEL_ID` / `HF_HOME` = the Qwen3.5-4B
snapshot at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). Override them through the environment elsewhere.

## Data

Raw datasets are not included (their licenses forbid redistribution). The code expects them under `datasets/` and
`datasets_vlm/` of this repository (CT-RATE, MR-RATE, OpenMind, AbdomenAtlas 3.0, INSPECT, Merlin, RadGenome-ChestCT,
3D-RAD, AMOS-MM, PETWB-REP, DeepTumorVQA, and the downstream and benchmark sets), converted by `scripts/data/`; the
manifests name them by absolute path under `/home/jovyan/data-1/woohyeon/Cube-repro/` (some entries under the node-local
`/tmp/cube_data/`). After moving the data elsewhere, `scripts/data/rebase_paths.py --old ... --new ...` rewrites them.

The large generated metadata (5.1 GB: `datasets/manifests`, `datasets/anatomy`, `finetune/cube_vl/layout_costs`,
`finetune/vlm/data_meta`; file list `artifacts/metadata_files.txt`) is kept out of git in
`artifacts/metadata_20261125.tar.zst` (156,971,825 bytes, sha256
`dc37585bc57d35310143c20fefd4f1142324a4aa72c8f83873a6d1281c99f2b0`; the 2026-11-20 bundle with its paths renamed, every
file compared equal with the rewritten tree). It contains report text derived from the datasets, so it must stay
private. Its copy is the private Hugging Face dataset `wooohyeooon/Cube-repro-metadata` (uploaded 2026-11-25, the
Hub's sha256 equal to the one above; the earlier bundle and the dataset's history were removed). To restore it:

```bash
hf download wooohyeooon/Cube-repro-metadata --repo-type dataset --local-dir artifacts   # when artifacts/ is empty
zstd -dc artifacts/metadata_20261125.tar.zst | tar -x
```

The same files are rebuilt from the raw data by `scripts/data/` (pretraining manifests, anatomy records, layout costs)
and `finetune/vlm/build_manifests.py` (`data_meta`). The bundle's `data_meta` equals the old repository's last copy (all
117 files compared on 2026-11-25).

No raw data is left on this server since 2026-11-25. The datasets that need a registration or data use agreement
(AMOS-MM, BraTS21, FLARE22 tuning set, NeuroQA images, ROOD-MRI) were packed on 2026-11-24 into
`datasets_private_20261124.tar.zst` (163,631,370,932 bytes, sha256
`e926e7114ee047d49d580c5ab13706ab0c0ad3090f809d832ac1565fedac83bb`, with a `.README.md` of sources and access routes);
the user moved it off data-1 on 2026-11-25. `tar -I zstd -xf` restores the folder `datasets_private/`; its datasets go
to `datasets/<name>`, `datasets_vlm/AMOS-MM` and `datasets/downstream_tasks/FLARE22_official`. Everything else was
deleted on 2026-11-24/25 and must be downloaded again: the Hugging Face datasets (CT-RATE, MR-RATE, OpenMind,
AbdomenAtlas 3.0 Mini, VoCo_Downstream, 3D-RAD, DeepTumorVQA2, RadGenome-ChestCT, the NeuroQA QA), the open downloads
(MSD, PI-CAI, PETWB-REP, Longitudinal-CT), and Merlin and INSPECT (Stanford AIMI's agreement); the data made from them
(the `npy256` CT corpus, OpenMind's HD-BET output, the MedARC atlas inputs) are rebuilt by `scripts/data/`; the CC-CCII
arrays `finetune/data/ccii3_256` that `finetune/data/ccii3_manifest_*.json` name have no builder here (CC-CCII was
dropped from the comparison).

Downstream caches (`finetune/data/cache/<task>_<spacing>mm`, gitignored) are built by the `prepare` modules; none is
on disk, so build them first.

## Weights

- All released weights without optimizer states (Cube, Cube-VL, Cube-VL after GRPO, vanilla I-JEPA):
  `cube_weights_20261121.tar.xz`, 32,096,165,980 bytes,
  sha256 `e6aa034be633b6e34d57cb585a11c61abb6f9d0a59dc9ee731c4cb2692a106a5`, built by `runs/weights_archive/pack.sh`;
  the user moved it off data-1 on 2026-11-25.
- Hugging Face (private): `wooohyeooon/Cube`, `wooohyeooon/Cube-VL`; their configs and cards are in `runs/release/`.
- The generic baseline's encoder (sha256 `b57538af5d4bf45449c58ec713a35db1ffda54b0b2d1b668d67a53ce5b7ffc6c`, not in
  the weights archive) and its export record were deleted on 2026-11-25 (user).
- Deleted with the old repository on 2026-11-25: the training checkpoints with optimizer states (pretraining
  `step55495.pt`, SFT `step11734.pt`, both GRPO runs, the two baselines' `step11099.pt`) and the generic baseline's
  fine-tuned downstream weights.

## Reproduce

1. **Cube**: `bash run_cube_pretrain.sh` (8 GPUs; defaults = the recorded arguments in
   `runs/cube_pretrain/step55495_meta.json`, 5 epochs = 55,495 steps), then
   `python scripts/release/export_jepa_target_encoder.py <run>/step55495.pt --expect-step 55495 --out <encoder.pt>`.
2. **Cube-VL**: `RUN_NAME=cube_vl STAGE=align bash run_cube_vl.sh`, then `RUN_NAME=cube_vl STAGE=sft bash run_cube_vl.sh`
   (the SFT's arguments: `runs/cube_vl_sft/info.json`; the launcher's header explains the 508 replayed steps).
3. **Cube-VL GRPO**: `run_cube_vl_grpo.sh` with the arguments of `runs/cube_vl_grpo/info.json` (from the SFT), then
   `runs/cube_vl_grpo_ep2/info.json` (from step 16964 of the first). Their `train.log` holds the prompt-sampling report
   (class balance, no-finding shares, the cap warning for MR-RATE).
4. **Benchmarks**: `bash run_cube_vl_eval_all.sh`, `bash run_cube_vl_benchmarks.sh`.
5. **Release**: `python scripts/release/export_hf_release.py cube` / `cube-vl`.
6. **Pretraining baselines** (Cube's recipe for 1 epoch = 11,099 steps; their arguments differ from Cube's only in
   `epochs`, the degradation switch, the save / validation intervals and the names: `runs/*_1ep/step11099_meta.json`):
   vanilla I-JEPA `NO_DEGRADATION=1`, generic `GENERIC_DEGRADATION=1`, each with
   `EPOCHS=1 VAL_EVERY_STEPS=2220 SAVE_EVERY_STEPS=1110 RUN_NAME=<name> WANDB_RUN_ID=<id> LOG=logs/<name>.log setsid nohup
   bash scripts/run_with_restarts.sh run_cube_pretrain.sh > logs/<name>.restarts.log 2>&1 &`, then
   `export_jepa_target_encoder.py <run>/step11099.pt --expect-step 11099 --out <encoder.pt> --check-build`. Cube itself
   also needs the CT degradation cache (`scripts/data/build_degradation_cache.py` -> `/tmp/cube_degcache`; without it CT
   metal / low-dose / CT motion fall back to the slice task); the two baselines do not read it.
7. **Downstream**: the caches (`python -m finetune.segmentation.prepare --task <task> --spacing <s>`,
   `python -m finetune.classification.prepare --task inspect`), then `WEIGHTS=<encoder.pt> OUT=<dir> bash run_downstream.sh`
   (8 GPUs as two 4-GPU lanes, ~8 h; the header lists the tasks and options) -> `<dir>/summary.md`. Single tasks:
   `run_segmentation.sh`, `run_classification.sh`, `python -m finetune.segmentation.rood --run-dir <rood run>`.

The records in `runs/` (`info.json`, `*_meta.json`, train logs) show the renamed paths and module names; the launchers
pass the same arguments. The SFT/GRPO cost table
`logs/qwen35/layout_costs/ct_layouts_chain7_sft.jsonl` is now `finetune/cube_vl/layout_costs/sft.jsonl` (the launcher's
recipe; the original file is gone, so the two were not compared byte for byte). The encoder
`checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt` (gone too) was the EMA target encoder of
`step55495.pt`, the export of step 1: the released `cube_encoder.safetensors` holds exactly those tensors (all 372
compared equal on 2026-11-20). The align run's checkpoint and record are not kept.

## Missing (not on disk anywhere, nor in the old repository's history on GitHub)

- every experiment result: the downstream run folders of Cube and vanilla I-JEPA (deleted 11/14 and 11/20), and on
  2026-11-25 (user) the run journal, the results pages and every other result record. CC-CCII also needs the
  HKBU split files (`--ccii-splits`), and ADNI its raw folder (`ADNI_Nifti_QC_N4`); neither is on disk.
- `third_party/neuroqa`, `third_party/sgmri_vqa` (commit d68025d), `third_party/braintrace`: the benchmarks' own
  evaluation code. Clone them again before `run_cube_vl_benchmarks.sh` / `scripts/eval/score_sgmri.py`.
- the old repository's `logs/` (for example the GRPO run's own `logs/qwen35/grpo_full/launch.sh`); the `info.json`
  records hold the full arguments instead.
- deleted with the old repository on 2026-11-25: the Cube-VL benchmark outputs (`finetune/results_report`, 3.6 GB, and
  `finetune/results_vlm`) and its never-pushed local branch `backup/3f3c0bb-before-cleanup` (2026-10-12).
