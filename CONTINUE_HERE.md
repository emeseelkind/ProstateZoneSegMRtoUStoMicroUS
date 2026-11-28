# ProstateZonesMRItoUStomicroUS — handoff / next steps (2026-11-26)

Open this file in a new chat and paste its contents (or point Claude at this
path) to pick the project back up. For full history/engineering detail see
`README.md` (long, chronological) — this file is just the current state and
what to do next.

## Goal

Get PZ/TZ zone segmentation working on 2D microUS (OPTIMUM/UA ExactVu frames)
by propagating an existing MRI-space zone model through paired TCIA MRI+3D-TRUS
data into 3D TRUS space, then bridging TRUS → 2D microUS.

## Pipeline status (main branch, stable, not being changed right now)

- **Stage 1** (`fit_point_affine.py`): per-patient rigid+affine MRI→US
  registration fit directly from TCIA's biopsy tip/base point correspondences.
  Validated: Dice 0.870 ± 0.043, leave-one-out point residual 1.54mm mean.
  Confirmed solid, not the bottleneck — don't re-investigate this unless new
  evidence shows otherwise.
- **Stage 2(c)** (zone segmentation head, DINOv3 backbone + linear decoder):
  best mean val Dice **0.4399** (generic backbone) / 0.4136 (microUS-domain-
  adapted backbone — adaptation did not help) / 0.4260 (row-axis FOV fix —
  flat on Dice but user judged predictions "a little better" visually).
- **MRI zone model itself** (MedSAM + box-atlas prompting) audited and
  confirmed geometrically sound (TZ deeper than PZ in 30/30 patients, zero
  collapsed class-pairs across ~900 slices).
- **Current best-supported explanation for the ~0.40–0.44 Dice ceiling:**
  not registration, not backbone, not the MRI zone model — most likely the
  disputed "biopsy-position-implies-PZ" labeling convention used to validate
  everything downstream (same concern raised independently by the clinician
  on the sibling project `ProstateZonesPRIMUS`, currently blocked on their
  input — see that project's own notes).

## New branch: `gmm_fem/` — started today, 2026-11-26

A registration method that does **not** use biopsy points at all (unlike
Stage 1), based on Rasoulian, Rohling & Abolmaesumi (IEEE TMI 2012), "Group-
Wise Registration of Point Sets for Statistical Shape Models":

- `ssm_build.py` — builds a population statistical shape model (SSM) of the
  MR gland surface via group-wise CPD registration (EM over a mean shape).
- `register_and_validate.py` — fits that SSM independently to each patient's
  own MR and US gland surface (CPD-rigid pre-pose + GMM-ASM shape refinement),
  then closed-form Kabsch-rigid between the two fits = the MRI→US transform.
- Explicitly named **"Phase 1 (SSM-only, no FEM term)"** in its own
  docstring — implies a planned Phase 2 that adds a biomechanical FEM
  deformation term on top of the rigid step. **That Phase 2 has not been
  designed yet.**

**Phase 1 real result (jobs 8095960 + 8096020, both finished clean today):**
SSM built from 120 patients, fit+validated on the same 30 held-out patients
Stage 1 uses. Dice mean **0.806 ± 0.071** (range 0.648–0.925), point residual
mean **15.78mm** / median 15.16mm, against ALL biopsy points fully held out
(none used to fit the transform — a strictly stronger test than Stage 1's
leave-one-out).

**This clearly underperforms the Stage 1 baseline** (0.870 Dice / 1.54mm
residual) — Dice only modestly worse, but residual ~10x worse. Not a fully
fair comparison (shape-only vs. point-supervised, final step is rigid-only
so far) but the gap is large.

### Open decision — not yet made

Whether to invest in designing/implementing Phase 2 (the FEM term), given
Phase 1 rigid-only result is well behind the existing baseline. Two ways to
think about it:
1. **Keep chasing it as a Stage 1 replacement** — only worth it if the FEM
   deformation term can close most of the 15mm-vs-1.5mm gap. Unverified
   whether that's realistic before building it.
2. **Value it for a different reason instead** — this is the only
   registration method in the project that doesn't require biopsy-point
   correspondences. Could matter for patients/datasets that lack them
   (useful even at ~15mm if the alternative is nothing). The 65+8-case
   mu-RegPro zone-label run below is exactly this kind of dataset (no TCIA
   biopsy points at all).

**Recommendation if picking this back up cold:** don't start building the
FEM term yet. First check whether tightening Phase 1's own rigid step buys
anything cheap (e.g. the independent MR-fit and US-fit each introduce their
own SSM-fitting error before the Kabsch step even runs — worth checking how
much of the 15mm is from that vs. genuine non-rigid deformation) before
committing to a full biomechanical model.

## Side thread: mu-RegPro zone labels (2026-11-24, done, unused so far)

`run_zone_model_muregpro.py` ran the existing MRI zone model directly on the
mu-RegPro challenge dataset's own MR images (own gland mask already shipped
in NIfTI — no TCIA registration involved at all). **Finished cleanly**: 65
train + 8 val cases, saved to
`/datasets/exactvu_pca/mu-regpro/{train,val}/mr_zone_labels/`, zero collapsed
class-pairs throughout (log: `logs/zone_model_muregpro-7999412.log`).

**Still not used for anything downstream, but the landmark connection is now
confirmed** (checked 2026-11-26, read both notebooks and inspected the raw
data directly rather than assuming):
- `explore_landmarks.ipynb` is unrelated to mu-RegPro — it's a TCIA-only
  visualization sanity check (one patient, MRI+US side by side with
  prostate contour + biopsy tip/base points), reusing this project's
  existing loaders. No new finding, nothing to act on.
- `explore_mu_regpro_slices.ipynb` establishes mu-RegPro's structure: MR/US
  NIfTI pairs, isotropic 0.8mm, but **different array shapes per modality**
  ((120,128,128) MR vs (81,118,88) US for case000001) — not a shared voxel
  grid, unlike TCIA. Each `*_labels.nii.gz` is `(6,Z,Y,X)`: channel 0 is the
  whole-gland mask (tens of thousands of voxels), channels 1-5 are small
  (~150-500 voxels each) and the notebook guessed these are 5 indexed
  anatomical landmarks matched by channel between MR and US for TRE
  scoring, but left it as a guess.
- **That guess is now confirmed**, independently of the notebook, by
  checking per-channel voxel counts directly across 3 cases: they track
  closely between MR and US within a case (e.g. case000002 channel 2: 531
  MR / 484 US voxels; channel 6 absent — 0 voxels — in *both* MR and US
  for cases 2 and 3, i.e. missing consistently together, not independently).
  That pattern only makes sense if channels 1-5 are the same 5 physical
  landmark points, annotated in both the MR and US volumes of a case. No
  official mu-RegPro documentation ships with the dataset
  (`/datasets/exactvu_pca/mu-regpro/` has no README/metadata file) to
  confirm from the source instead — this is inference from the data
  itself, not a citation, but it's now a checked fact rather than an open
  flag.
- **Practical implication:** mu-RegPro genuinely is an independent,
  biopsy-point-free, paired MR+US landmark validation set — exactly what
  `gmm_fem`'s open question (below) needs. Not yet exploited: no one has
  extracted these landmark voxel coordinates into physical-space point
  pairs or run `gmm_fem`'s registration against them.

## Suggested order of operations

1. ~~Read `explore_landmarks.ipynb` and `explore_mu_regpro_slices.ipynb`~~ —
   **done 2026-11-26**, see the mu-RegPro section above. `explore_landmarks`
   was an unrelated TCIA sanity check; mu-RegPro's matched MR/US landmark
   channels are now confirmed (data-level check, not just a notebook guess).
2. Build the mu-RegPro landmark extraction step: pull the 5 landmark
   channels' voxel centroids out of `mr_labels`/`us_labels`, convert to
   physical space per case, and run them through `gmm_fem`'s
   registration — this is now a clean, biopsy-point-free validation set for
   that method, strictly better than TCIA's position-proxy points for this
   purpose. Not yet built; nothing in the repo does this extraction today.
3. Decide the `gmm_fem` Phase 2 (FEM term) open question above — possibly
   informed by step 2's result, and/or by the cheap diagnostic (how much of
   the 15mm TCIA residual is independent SSM-fit noise vs. real non-rigid
   deformation) before committing to a biomechanical model.
4. Stage 3 (inference on OPTIMUM, validation against ProstateZonesPRIMUS
   needle-tip ground truth) is still blocked on the same clinician input as
   the sibling project — don't restart it expecting a quantitative answer
   until that's resolved.

## Key paths

- Main pipeline scripts: project root (`fit_point_affine.py`,
  `run_zone_model.py`, `extract_us_slices.py`, `train_zone_segmentation_head.py`, …)
- New branch: `gmm_fem/` (scripts + `outputs/gmm_fem/` for `ssm.npz`,
  `gmm_fem_summary.csv`)
- mu-RegPro output: `/datasets/exactvu_pca/mu-regpro/{train,val}/mr_zone_labels/`
- Logs: `logs/*.log` (named by sbatch job name + SLURM job ID)
- Full chronological detail: `README.md`
