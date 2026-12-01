# finetune/

Fine-tuning code of the Cube encoder (segmentation, classification) and of Cube-VL.

## Cube encoder: segmentation and classification

One trainer per task type; the tasks are listed in each package's `tasks.py`. Both load the Cube encoder
(`checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt`; `--weights` also takes the release's
`cube_encoder.safetensors`, `--weights none` trains the same network from a random initialisation) and train every
weight.

| package | tasks | launcher |
|---|---|---|
| `segmentation/` | `brats21` (BraTS 2021: 4 MRI sequences, TC / WT / ET), `mmwhs` (MM-WHS CT + MR, 7 structures), `hippocampus`, `heart` (MSD), `amos` (AMOS, 15 organs), `btcv` (BTCV, 13 organs), `rood` (ROOD-MRI hippocampus; `rood.py` scores the 55 degraded test sets), `lits`, `lung`, `hvs` (MSD liver / lung / hepatic vessel CT, Dice on the native grid) | `run_segmentation.sh` |
| `classification/` | `adni` (CN / MCI / AD), `adni_cn_ad`, `ccii` (CC-CCII), `inspect` (INSPECT pulmonary embolism), `lidc` (LIDC-IDRI nodule malignancy) | `run_classification.sh` |

1. **Cache** (CPU, resumable): `python -m finetune.segmentation.prepare --task <task>` or
   `python -m finetune.classification.prepare --task <task>` -> `finetune/data/cache/<task>_<spacing>mm`. The splits:
   `finetune/data/*_niftimanifest_*.json` (BraTS, MM-WHS, MSD Hippocampus / Heart, AMOS, BTCV), `segmentation/splits/`
   (LiTS, Lung, HVS), `finetune/data/adni3_manifest_*.json` (ADNI; `--adni-manifest` rebuilds them). ADNI needs
   `--adni-root`, CC-CCII the HKBU Clean-CC-CCII split files (`--ccii-splits`).
2. **Train**: `TASK=<task> GPUS=0,1,2,3 bash run_segmentation.sh` (or `run_classification.sh`); global batch 16 on any
   GPU count that divides 16, the same samples in the same order at any count; `RESUME=1` continues a run.
3. **Results** in the output folder: `results.json` = the test of the validation-best checkpoint (`best.pt`);
   `validation.jsonl` (every evaluation),
   `evaluations/<split>_step<N>.json` (per case).

Recipes (the docstrings of `segmentation/train.py` and `classification/train.py`): segmentation 18,750 updates of 16
crops of 160^3, AdamW lr 1e-4, validation at every 10 % of the schedule (LiTS and Lung also every 500 updates), the
test once at the end on `best.pt`;
classification per task in `classification/tasks.py`. `common.py` holds the encoder loader and the Primus-M
configuration, the schedule, the step-indexed sampler and the run records.

## Cube-VL

- `cube_vl/`: `train.py` (align / SFT; launcher `run_cube_vl.sh`), `eval.py` (`run_cube_vl_eval.sh`,
  `run_cube_vl_benchmarks.sh`, all benchmarks `run_cube_vl_eval_all.sh`), `grpo.py` (+ `graph_decode.py`, `sampling.py`,
  `rewards.py`; `run_cube_vl_grpo.sh`), `dataset.py`, `sampler.py` (cost-balanced batches from `layout_costs/`),
  `ckpt_store.py`. Model code: `cube/vlm/cube_vl.py`, `projectors.py`. Internal names keep "octo" (`Octo3DVision`,
  the `octo3d.*` weight keys of every Cube-VL checkpoint and release).
- `vlm/`: `dataset.py`, `build_manifests.py`, `eval_deeptumorvqa.py` (DTV2 prompt and letter parse), `report_metrics.py`,
  `merge_report_parts.py`, `ctrate_labeler.py`, `score_*.py`; `data_meta/` = the manifests.
