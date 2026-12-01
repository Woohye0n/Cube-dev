# Generic-degradation I-JEPA baseline (2026-11-22/23)

Cube's recipe for 1 epoch (11,099 steps) with `--generic-degradation`: the context encoder sees one of Gaussian noise
(sigma U(0.01, 0.10)), Gaussian blur (sigma U(0.5, 1.5) voxels) or low resolution (factor U(1.5, 3)), equal shares per
batch, the target encoder the clean volume (`cube/data/generic_degradation.py`). Run on gpu-2-0 (8x B200) as
`jepa_primusm_ras2mm_generic1ep_261122`, 2026-11-22 15:52 - 19:25 UTC, W&B run `generic1ep_261122`.

- `step11099_meta.json`: the checkpoint's arguments, scheduler state, best and final validation loss. The validations
  (`[val]` lines of `pretrain/train.log`), step 2,220 / 4,440 / 6,660 / 8,880 / final: 0.0502 / 0.0468 / 0.0487 / 0.0504 /
  0.0516.
- `pretrain/`: the training log without its progress bars (192 OpenMind volumes were
  truncated on disk since their download and were skipped).

Deleted on 2026-11-25 (user): every weight of this run (the checkpoints and the fine-tuned downstream weights with
the old repository, then the exported EMA target encoder and its export record) and the downstream run's records (configs,
results, per-case evaluations, `summary.md`, `rood_severity.md`). Rebuilding them means rerunning the pretraining
(step 6 of the top README) and `run_downstream.sh` (step 7).
