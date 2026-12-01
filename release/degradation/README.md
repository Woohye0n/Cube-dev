# Degradation synthesis

Synthetic CT and MRI degradations: eight tasks, each turning a clean volume into a degraded one.

```
degradation/
  __init__.py          re-exports tasks.py
  tasks.py             task registry, default parameters (CubeParams / CUBE), synthesize / synthesize_batch, routing, seeds
  slice_thickness.py   task 0      mri_motion.py   task 1      mri_b0.py   task 2      mri_b1.py   task 3
  ct_metal.py          task 4      ct_low_dose.py  task 5      ct_motion.py task 6     mri_gibbs.py task 7
  _kspace.py           centred FFTs, central k-space masks, torchkbnufft rigid-motion engine
  _ct_projection.py    parallel-beam Radon / FBP for the CT tasks
  _metal_devices.py    implant geometries placed from anatomy records
  _ct_anatomy.py       anatomy-record lookup (AnatomyIndex)
  examples/apply_tasks.py   apply every task to a NIfTI and write mid-slice PNGs
```

Dependencies: torch, numpy, torchkbnufft (tasks 1 and 2); nibabel + matplotlib for the example only.

## Tasks

| id | task | modality | grid | degradation |
|---|---|---|---|---|
| 0 | `slice_thickness` | CT, MRI | model | thick slices: slice-profile integration along D, every k-th slice kept, nearest-neighbour upsampling |
| 1 | `mri_motion` | MRI | model | rigid motion during the k-space acquisition (ghosting, blurring) |
| 2 | `mri_b0` | MRI | model | B0 inhomogeneity: distortion along a phase-encode axis, signal dropout at air / tissue interfaces |
| 3 | `mri_b1` | MRI | model | B1 transmit / receive inhomogeneity: a smooth intensity bias |
| 4 | `ct_metal` | CT | scan | metal artifacts of an implant placed with the volume's anatomy record (beam hardening, photon starvation) |
| 5 | `ct_low_dose` | CT | scan | low-dose noise from a projection-domain simulation |
| 6 | `ct_motion` | CT | scan | rigid in-plane motion during the scan (streaks) |
| 7 | `mri_gibbs` | MRI | model | Gibbs ringing from truncated k-space |

## Usage

Volumes are `[D, H, W]` float tensors in [0, 1], D = the slice axis, on the grid of their task (`TASKS[i].grid`):
`"model"` is the 2 mm isotropic grid of 160^3 (the MRI tasks' voxel-unit parameters and the slice thicknesses of
2 / 3 / 4 voxels assume 2 mm), `"scan"` is the whole scan resampled to 256^3 in its own array axes (the CT projection
tasks; the metal task's anatomy record describes this array). `examples/apply_tasks.py` builds both from a NIfTI.

```python
import sys; sys.path.insert(0, "/path/to/Cube")   # the folder that holds degradation/
import degradation as dg

# one volume; seed=None continues the global random streams instead
y = dg.synthesize(mri, "mri_b0", sequence_type=dg.infer_sequence_type(path), seed=0)
y = dg.synthesize(mri, "mri_gibbs", native_shape=native, seed=0)
y = dg.synthesize(ct, "slice_thickness", modality="ct", seed=0)
y = dg.synthesize(scan, "ct_low_dose", seed=0)                   # scan: the whole CT at 256^3

# metal: needs the volume's anatomy record (looked up by the record's "key")
rec = dg.AnatomyIndex(["/path/to/anatomy_records.jsonl"]).raw(key)
y = dg.synthesize(scan, "ct_metal", anatomy=rec, seed=0)

# a batch [B, 1, D, H, W] on one grid, one task per item
out = dg.synthesize_batch(mri_vols, [0, 1, 7, 2, 3], modalities=["mr"] * 5, sequence_types=seqs, seed=0)

dg.TASKS[2], dg.CUBE.b0_shift_range, dg.eligible_tasks("ct"), dg.draw_task("mr")
```

| input | task | meaning |
|---|---|---|
| `modality` | slice thickness | `"ct"` (trapezoidal slice profile) or `"mr"` (Gaussian RF profile) |
| `sequence_type` | B0, B1 | `epi`, `spgr_t1w` or `structural` (`infer_sequence_type(path)` guesses it from the path) |
| `anatomy` | metal | the volume's anatomy record (a JSON line or dict; `AnatomyIndex(files).raw(key)` reads one by its `key`) |
| `native_shape` | Gibbs | the acquired matrix across the field of view (`examples/apply_tasks.py` computes it from the NIfTI); missing -> the array shape |
| `params` | all | a `CubeParams` with other synthesis parameters (default `CUBE`) |

With a fixed seed the results are reproducible on the CPU; on CUDA, random numbers differ from the CPU's and some
kernels are not deterministic.

## Example

PNGs of clean / degraded / difference mid-slices for every task of the volume's modality, each on its grid (nothing is
written outside `--out`):

```
python examples/apply_tasks.py /path/to/volume.nii.gz --out /path/to/pngs --modality ct|mr [--seed 0] [--device cpu]
       [--anatomy-jsonl /path/to/anatomy_records.jsonl --anatomy-key <record key>]   # metal
```
