# Vanilla I-JEPA baseline (2026-11-19)

Cube's recipe for 1 epoch (11,099 steps) with `--no-degradation` (the context encoder sees the clean volume):
`jepa_primusm_ras2mm_clean1ep_261119`, W&B run `clean1ep_261119`. `step11099_meta.json` holds the checkpoint's arguments,
scheduler state, best (0.0740) and final (0.0807) validation loss. Its weights are in the weights archive (`vanilla_ijepa`); the run's own
checkpoints (`checkpoints/jepa_primusm_ras2mm_clean1ep_261119` of the old repository) were deleted with it on 2026-11-25. Its downstream and ROOD-MRI run folders were deleted; their
numbers and the run journal were deleted on 2026-11-25.
