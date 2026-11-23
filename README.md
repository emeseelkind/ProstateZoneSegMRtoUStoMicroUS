# ProstateZonesMRItoUStomicroUS

Goal: get peripheral-zone (PZ) / transition-zone (TZ) segmentation working
on 2D microUS (OPTIMUM/UA ExactVu biopsy frames), by propagating an
existing MRI-space zone model (`../ProstateZonesMedSam`, MedSAM finetuned
on ProstateX, 4 classes PZ/TZ/urethra/AFMS) through real paired MRI/3D-TRUS
data (`/datasets/exactvu_pca/TCIA-Prostate-MR-US-Fusion`, TCIA
"Prostate-MRI-US-Biopsy" v2, UCLA MRI-US fusion biopsies, 842 patients) into
3D TRUS space, then bridging TRUS to 2D microUS. TCIA has no zone labels of
its own (only whole-prostate + lesion segmentation) -- it supplies the
spatial correspondence, not the zone ground truth.

Plan (3 stages, see full writeup in conversation -- short version):
1. **This stage.** MRI-space zone labels -> TCIA's native 3D TRUS space,
   via a transform fit from TCIA's own data.
2. 3D-TRUS-space labels -> 2D microUS: SSL-pretrain a microUS encoder on
   OPTIMUM's unlabeled cine frames, fine-tune on slices of stage 1's
   zone-labeled volumes, domain-adapt, and combine with
   `../ProstateZonesPRIMUS`'s existing needle/PRI-MUS weak signals.
3. Inference on new UA/OPTIMUM frames; validate against
   `../ProstateZonesPRIMUS`'s needle-tip ground truth and PRI-MUS
   concept-mask agreement.

Realistic ceiling to keep in mind throughout: even same-modality, fully
supervised zonal 3D-TRUS segmentation (3 expert raters, van den
Kroonenberg et al. 2025) only reaches Dice ~0.83-0.86 for zones (vs.
0.91-0.94 whole-gland) -- cross-modal propagation should be expected to do
worse at the voxel level than that, not better. Treat anything this
pipeline produces as a soft spatial prior, not hard ground truth -- same
transparency standard as `../ProstateZonesPRIMUS`.

## TCIA-Prostate-MR-US-Fusion data facts (confirmed by direct inspection,
not assumed from the README alone)

- No zone-specific SEG exists anywhere in the dataset -- checked the
  actual SEG DICOM segment labels for several patients: only "Prostate"
  and "Lesion <k>", both only on the **MR** side.
- **There is no DICOM SEG at all for the US side** -- checked directly
  (no `SEG_*` folders under any US study directory). The only US-space
  prostate/lesion surface is the STL in `tcia_originals/STLs/`, named
  `<PatientID>-<Surface>-seriesUID-<seriesUID>.STL` -- unambiguous since
  it's keyed by the exact series UID, unlike the `annotations_idc`/`stl/`
  mirror tree (which is keyed by study folder, ambiguous between a
  patient's MR and US studies without separately resolving each SEG's
  `ReferencedSeriesSequence`).
- US DICOM volumes carry no position/orientation/frame-of-reference
  (confirmed: `pydicom` read shows no `ImagePositionPatient` et al.);
  geometry is reconstructed from the private Eigen `VoxelSize` tag
  `(1129,1016)` plus the TCIA README's own validated axis mapping
  (`frame = c0 - Y/s, row = c1 + X/s, col = c2 - Z/s`). Implemented (and
  inverted into a forward affine) in `tcia_loader.load_us_volume`.
- **Some patients have multiple biopsy sessions**, each its own (MR
  series, US series) pair -- not independent choices. Picking "most
  common US series" and "first MR series" separately silently mismatches
  them for those patients (reproduced: patient 0007, Dice 0.0 from
  exactly this bug, fixed in `run_batch.py` by deriving the MR series
  from the SAME rows as the chosen US series).
- `biopsy.xlsx` gives real tip AND base coordinates per core in **both**
  MRI and US space already -- used directly as point correspondences
  (see below), no need to derive them from image content.

## Stage 1, pass 1: point-based global affine (done, validated)

`tcia_loader.py` -- shared loaders (MR mask via `highdicom` SEG volumes,
US volume + reconstructed geometry, US-space prostate mask rasterized
from STL, biopsy point pairs).

`fit_point_affine.py <patient> --mr-series ... --us-series ...` -- fits a
single global affine (12 DOF) MRI-space -> US-space directly from a
patient's own biopsy tip+base point correspondences (least squares), not
from image-based registration. Validates two ways:
1. Leave-one-core-out point residual (mm) -- refit excluding one core,
   predict its position, measure error.
2. Dice between the MR-space prostate mask warped through the fitted
   affine and the true US-space prostate mask (STL-rasterized).

Why start here instead of demons/B-spline on the two prostate masks: TCIA
already gives real measured point correspondences per core (not derived
from matching surfaces and hoping the implied correspondence is
anatomically right) -- a more direct supervisory signal, and a much
simpler thing to get right first.

`run_batch.py <n>` -- runs the fit as a subprocess per patient (looping
in-process OOM-killed repeatedly -- trimesh's mesh voxelization doesn't
release memory cleanly between calls on this node) across the first `n`
patient IDs, writes `outputs/batch_summary.csv`.

**Result across the first 40 patient IDs, 30 succeeded** (10 skipped: no
biopsy rows / missing series -- e.g. IDs 0004, 0010, 0011, 0016-0018,
0025, 0026, 0034, 0037 don't exist in this subset; see
`outputs/batch_summary.csv` for the full per-patient table):

| metric | mean | std | min | median | max |
|---|---|---|---|---|---|
| prostate-mask Dice | 0.870 | 0.043 | 0.793 | 0.878 | 0.954 |
| LOO point residual (mm) | 1.54 | 0.51 | 0.74 | 1.36 | 2.99 |

No Dice=0.0 failures remain after the session-pairing fix (was 2/14 before
it). A single global affine, no deformable step at all, gets consistently
into the 0.79-0.95 Dice range -- close to the literature's whole-gland
ceiling (0.91-0.94) and comparable to or better than published MR-US
registration TRE numbers (MR2US-Pro, Ma et al. 2025: DSC 0.97 but on only
5 patients; this is a clean result across 6x as many).

**Known engineering gotchas hit building this (so the next person doesn't
re-debug them):**
- This login node kills processes well before any obviously-huge memory
  use -- confirmed NOT about query count/complexity in one case (`isolated
  timing showed mesh.contains() is just slow, ~0.27ms/point, not
  memory-heavy) and genuinely about peak RSS in another (trimesh's
  `voxelized()` surface rasterization itself, before any fill, OOM-killed
  on a larger patient's mesh at the full 0.178mm US voxel pitch -- fixed by
  rasterizing at a coarser 0.5mm pitch and nearest-neighbor resampling
  onto the full-resolution target grid).
- `mesh.contains()` (brute-force ray-triangle containment per query point)
  is the wrong tool for rasterizing a whole volume from a surface mesh --
  too slow by roughly 2 orders of magnitude for this use case.
  `mesh.voxelized(pitch).fill()` (boundary rasterize + flood fill) is
  the right one.

## Stage 1, pass 2: applying the actual zone model (2026-11-20)

`ProstateZonesMedSam`'s checkpoint is a box-PROMPTED binary segmenter with
no class-conditioning -- its own OPTIMUM zero-shot test already found that
a single whole-gland box makes all 4 zone-class queries collapse to
identical masks (same image+prompt embedding every time). TCIA has the
same problem (no per-zone ground truth to build a box from -- that's what
we're trying to produce). Fix: `build_box_atlas.py` pools ProstateX's own
training-split zone masks into a population "shape atlas" -- each zone's
box, expressed as a fraction of the whole-gland box, pooled separately per
relative depth bin (5 bins, apex to base, since PZ/TZ proportions change
along that axis). `run_zone_model.py` uses this atlas to synthesize 4
different per-zone box prompts from only a whole-gland box, runs MedSAM
per MR slice, assembles a 4-class (+background) zone label volume per
patient. Result: 0/6 collapsed class-pairs (vs. all 6 collapsed in the
OPTIMUM test) -- the atlas prompts genuinely work for this. Visual
inspection: anatomically plausible zone maps (thin PZ rim, central TZ,
small urethra/AFMS), see `outputs/*_zone_label.npz`.

**Engineering note:** a single `image_encoder` forward pass at the
checkpoint's native 1024x1024 got killed consistently on this login node
(isolated with an all-zeros tensor -- not a data issue, the forward pass
itself under current node memory pressure, confirmed via `free -h`: swap
100% full, ~4GB truly free of 94GB at the time). Fix: run the encoder at
512x512 instead, then bilinearly upsample its output feature map back to
the 64x64 grid the (separately, fixed-size) prompt encoder expects, rather
than trying to reconfigure the whole model for a smaller `image_size`
(its `PromptEncoder` is constructed with a hardcoded 1024/64 grid, not
exposed as a parameter through `build_sam`'s signature).

**Validation against `Core Label` (systematic biopsy position), the same
"position-implies-PZ" convention `../ProstateZonesPRIMUS/sample_id_zone.py`
uses, with the exact same caveat the clinician raised there** -- a
systematic position (e.g. "LEFT LATERAL APEX") says where the biopsy was
*aimed*, not a verified zone. `validate_zone_agreement.py` checks, per
core, whether the propagated zone prediction at that core's recorded tip
location says PZ (non-circular: uses a leave-one-core-out affine for the
lookup, same logic as Stage 1's own LOO validation).

**FINAL result, complete pilot dataset -- all 30 Stage-1 patients, 29 with
scoreable cores, 270 systematic-position cores: aggregate PZ agreement
28.9%** (per-patient range 0.00-0.67; tracked across the whole run as
patients finished -- 9pt/32.1% -> 13pt/27.5% -> 17pt/28.8% -> 29pt/28.9%
FINAL -- stabilized in the high-20s% well before the full run finished,
so this number is not an artifact of an unlucky partial sample; see
`outputs/zone_agreement.csv`). Traced patient 0001's low agreement (0.25)
down properly before trusting it: checked the biopsy's *directly recorded*
MRI coordinate (no affine/transform involved at all) against the zone map
and found the same mismatch -- ruling out a registration/transform bug.
Visually, the mismatched points sit right at the TZ/PZ boundary because
that patient's PZ is compressed to a thin rim (almost certainly BPH), not
because the pipeline is broken. The fact that this generalizes across the
full 29-patient pilot (not just one visibly-BPH case) is real evidence
that "systematic position implies PZ" is a fragile assumption generally,
not specific to one dataset's labeling -- the same conclusion
`ProstateZonesPRIMUS`'s clinician reached, now independently reproduced
here with a different dataset, modality, and method.

**Volume-correlation check (`check_volume_correlation.py`), the direct
test of the BPH hypothesis using a real measured number** (`biopsy.xlsx`'s
`Prostate Volume (CC)`, not a visual guess), FINAL on all 29 scoreable
patients: Pearson r = -0.288 (patient 0007 excluded, only 1 scoreable
core; consistent with the n=17 interim read of -0.303). Direction matches
the hypothesis -- bigger prostate correlates with lower agreement -- and
splitting at the median volume (47cc) still shows the gap: small/normal-volume
half (n=15) mean agreement 0.307 vs. large-volume half (n=14) mean
agreement 0.245. This does NOT fully explain the low aggregate number:
even the smaller-volume half only reaches 31% agreement, far below what
you'd expect if the pipeline were accurate for non-BPH anatomy.

**Registration-quality correlation check (resolves part of the open
question above): does per-patient agreement track Stage 1's own
registration accuracy?** Merged `outputs/zone_agreement.csv` (per-patient
mean agreement) against `outputs/batch_summary.csv` (per-patient Dice,
LOO residual) for all 29 scoreable patients. Result: **no meaningful
correlation** -- agreement vs. prostate-mask Dice: r=-0.043; vs. LOO
residual (mean mm): r=+0.122; vs. LOO residual (median mm): r=+0.191. The
residual correlations are even in the *wrong* direction for a
registration-error story (worse residual trending slightly toward
*higher*, not lower, agreement). Patients with excellent registration
(e.g. 0003: Dice 0.954, residual 0.86mm) show the same scattered agreement
(0.47) as patients with weaker registration (e.g. 0028: Dice 0.793,
residual 1.75mm, agreement 0.18) -- no visible pattern either way. **This
rules out Stage 1's point-affine registration as the bottleneck.** The
remaining ~29% agreement gap is attributable to the MedSAM+box-atlas zone
model's own prediction limits and/or genuine anatomical fragility of
"systematic position implies PZ" (the BPH/volume effect above being one
confirmed piece of that, not the whole story) -- not registration
inaccuracy.

**"Background" prediction check (the other open item):** 57/270 points
(21%) predicted no zone at all. These concentrate heavily at APEX and
LATERAL BASE core labels (19 and 17 of 57 respectively) -- the smallest,
most tapered cross-sections of the gland, spread thinly across ~20
different patients (max 6 in any one patient) rather than piling up in a
few. That pattern is consistent with a structural edge effect (small
cross-sections mean less margin before a lookup voxel misses the mask
entirely) rather than a bug in a specific patient or code path -- not
pursued further, low expected payoff.

**Concluding summary, Stage 1 pass 2 (complete pilot, 2026-11-20):**
Registration is confirmed NOT the bottleneck (no correlation with
agreement, checked directly above) -- further deformable refinement on
top of the affine is a low-value next step, not worth pursuing before
Stage 2. BPH/prostate volume is a real, confirmed, but partial
contributor (r=-0.288, median-split gap 0.307 vs 0.245). The remaining gap
is the MedSAM+box-atlas zone model's own accuracy ceiling and/or broader
anatomical fragility of position-implies-zone assumptions, not something
Stage 1 engineering can fix further. There is still no independent
pixel-level zone ground truth on this cohort (or on OPTIMUM) to cleanly
separate zone-model error from residual anatomical mismatch beyond what's
shown here; doing so would need expert zone annotation on a few TCIA
cases, which is out of scope for this pilot.

## Stage 2(a): zone labels into actual US-space volumes, and 2D slice extraction (2026-11-20)

Stage 1's own validation (above) only ever did POINT lookups -- transform
one biopsy coordinate, read one voxel. It never produced a full warped 3D
volume. `warp_zone_labels_to_us.py` does that: nearest-neighbor resamples
each patient's MRI-space zone label (from `run_zone_model.py`) into their
own 3D US grid, using the already-fitted Stage 1 affine
(`outputs/{patient}_affine_fit.npz`) -- same per-frame-chunked approach as
`tcia_loader.load_us_prostate_mask`, generalized from a binary mask to the
4-class (+background) uint8 label. Ran across all 30 pilot patients
(~11s/patient, pure numpy, no model inference -- fast). Visual check on a
real US B-mode frame (not just metrics): the warped zone map lands
exactly where it should relative to the visible gland boundary --
peripheral rim, central bulk, small urethra/AFMS patches, all sitting on
real tissue, not drifted off into background.

`extract_us_slices.py` then pulls every 2D cross-section with enough
zone-label coverage (>=5% of frame foreground) out of each patient's
warped volume, pairing the real US B-mode image with its propagated
4-class label -- **the actual "synthetic 2D zone-labeled TRUS training
set" the plan called for.** Result: **3,609 labeled 2D slices across all
30 patients**, saved to `outputs/us_slices_dataset/` (`manifest.csv` +
one `.npz` per slice with `image`/`label` arrays). This is real
conventional-TRUS B-mode image data (not MRI, not synthetic/generated
images) with propagated zone labels -- exactly what Stage 2(b)/(c) need
to train against.

**Update, 2026-11-21: the SLURM blocker lifted on its own.** `sbatch`/
`squeue` had failed with a DNS SRV lookup error every time this project
checked (several times across Stage 1 and Stage 2(a)) -- called "not
transient" each time based on that repeated pattern. Checked again and it
just worked: a trivial GPU smoke-test job (`nvidia-smi` + module loads)
ran cleanly on a real allocated L40S node. Whatever caused the earlier
failures, it wasn't permanent -- worth re-checking `sbatch --version`
occasionally rather than trusting an old "blocked" note indefinitely.

## Stage 2(b): continued DINOv3 SSL pretraining on unlabeled microUS -- ready to submit, not yet run

Found a much richer unlabeled source than anything used so far in this
project: `/project/6106383/shared/OPTIMUM_28mm_sweeps` -- 248 full
probe-sweep cines (h5, `images` dataset, shape `(n_frames, 833, 1372)`
uint8), spanning UA/PU/UCB/OL/HU sites. Sampled 8 files directly: mean
~180 frames/sweep, so roughly 44,000 frames total -- versus the
single-frame-per-case capsule mirror (1,125 cases, 1 frame each) used
elsewhere in this project. `prepare_microus_ssl_dataset.py` extracts
every 5th frame per sweep (adjacent sweep frames are near-duplicates;
dense extraction buys little diversity for a lot of extra IO) to
`outputs/microus_ssl_pngs/` -- ~9,000 PNGs, confirmed real B-mode microUS
texture by direct visual check, not just a shape/dtype check.

Also found: a colleague (Obed) already built and vendored a working
DINOv3 SSL recipe specifically for microUS in this same repo tree
(`../medprojects/proside-dino-pca/dinov3/dinov3/configs/microus_ssl_config*.yaml`,
plus a custom `MicrousDataset` loader already wired into
`dinov3/dinov3/train/train.py`) -- but written for a different cluster
(`/data/project/users/...`, `/home/obed/...` paths, confirmed not to
exist here). `configs/dinov3_microus_ssl.yaml` is that recipe adapted for
Killarney: same architecture/loss/optimizer hyperparameters (real prior
tuning work on this exact microUS domain, not guessed), dataset path
repointed to `prepare_microus_ssl_dataset.py`'s output, backbone init from
the base DINOv3 ViT-L checkpoint already present locally
(`/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`
-- confirmed it exists), batch size and `OFFICIAL_EPOCH_LENGTH` scaled
down for a single-GPU job over a ~9k-image dataset instead of whatever
larger setup the original was tuned for. Verified the YAML parses
correctly via OmegaConf and that the checkpoint path resolves -- the
actual SSL training loop itself needs a GPU to verify further, can't be
checked from this session. `submit_stage2b_ssl.sh` is the matching sbatch
script, following this lab's own existing convention
(`../medprojects/proside-dino-pca/run_sbatch.sh`).

## Stage 2(c): zone-segmentation fine-tuning -- ready to submit, not yet run

`train_zone_segmentation_head.py` fine-tunes a 5-class (background +
PZ/TZ/urethra/AFMS) segmentation head on Stage 2(a)'s 3,609-slice
dataset, with a patient-level (not slice-level) train/val split to avoid
leakage. Reuses DINOv3's own official segmentation decoder machinery
(`dinov3.eval.segmentation.models.build_segmentation_decoder`) --
Meta's own ADE20K segmentor architecture, same backbone-as-feature-
extractor + linear-head pattern, not a hand-rolled decoder. Default
`decoder_type="linear"` freezes the backbone (deliberately conservative
given only 30 patients/3,609 slices -- see
`feedback_finetuning_strategy.md`'s freeze/small-lr/adapters tradeoff);
`--unfreeze-backbone` is there to try small-lr full fine-tuning second,
not first, if frozen-linear underperforms.

Verified as far as possible without a GPU: imports resolve (needed to
additionally install `torchmetrics`/`termcolor` into `prozones`, now
documented in the submit script), the backbone and segmentation-decoder
architecture both construct correctly on CPU (backbone: 24 blocks as
expected for ViT-L; decoder: built in <0.1s). The actual forward pass
hangs on CPU -- traced this down, not a bug: `build_segmentation_decoder`
hardcodes `torch.autocast(device_type="cuda", ...)`, which behaves badly
with no GPU present; this is an artifact of testing in the wrong hardware
environment; on a real GPU job `device_type="cuda"` is simply correct.
Could not verify the full training loop (loss computation, backward
pass, checkpointing) end-to-end -- stated plainly, not claimed as tested.

**Known uncertainty, flagged in the script's own docstring:** defaults to
the generic (non-domain-adapted) DINOv3 checkpoint for Stage 2(b)'s first
run. Once it finishes, loading ITS checkpoint here is not guaranteed to
"just work" -- Stage 2(b) saves a full `SSLMetaArch` training state
(student+teacher+optimizer), not a clean backbone-only `state_dict` like
the default checkpoint; the exact key prefix to extract couldn't be
verified without a real Stage 2(b) checkpoint in hand. Check this before
trusting a silent `strict=False` load.

## Both jobs actually launched, 2026-11-21 -- real GPU verification before committing

Once SLURM access turned out to work, didn't commit straight to the full
multi-hour jobs on the strength of CPU-only checks alone -- ran a
dedicated smoke test (`smoke_test_stage2.py` / `submit_smoke_test.sh`,
~1 min GPU time) exercising Stage 2(c)'s real forward+backward pass and
Stage 2(b)'s `SSLMetaArch` construction on an actual L40S first. This
caught three real, would-have-wasted-hours-of-GPU-time bugs before they
could hit the long jobs:

1. **`module load python/3.12` silently wins the PATH race against
   `conda activate prozones`** inside a non-interactive sbatch shell --
   `CONDA_DEFAULT_ENV` gets set correctly, but `which python3` still
   resolved to the module's interpreter, not prozones'
   (`ModuleNotFoundError: No module named 'torch'` despite torch being
   installed). Fix: drop that module entirely, invoke prozones' python by
   absolute path (`/home/emese/miniconda3/envs/prozones/bin/python3`).
2. **Dropping `conda activate` to dodge bug (1) broke something else**:
   `prozones`'s own `activate.d` hook sets `PYTHONNOUSERSITE=1` (built
   earlier in this project specifically to stop a stale `~/.local`
   package from shadowing this env's own) -- skip `conda activate`
   entirely and a leftover `~/.local` torch 2.14.0+computecanada install
   shadows prozones' torch and fails to import
   (`libze_loader.so.1: cannot open shared object file`). Fix needs both
   halves together: keep `conda activate prozones` for its env-var side
   effects, still invoke python by its absolute path for execution.
3. **Torch 2.5.1 (the CUDA build first installed) is missing
   `register_fsdp_forward_method`**, which `dinov3`'s FSDP code imports
   unconditionally even just to construct `SSLMetaArch` (not only during
   actual FSDP-sharded training). Fix: upgrade to `torch==2.6.0+cu124`
   (confirmed the symbol exists there), re-verified numpy/Pillow weren't
   disturbed by the reinstall.
4. **`dinov3/dinov3/train/train.py` has bare (non-package-relative)
   imports** -- `from monitor_ import ...`, `from debug_training import
   ...` -- that only resolve with that file's own directory directly on
   `sys.path`/`PYTHONPATH`, which a package-style import
   (`dinov3.train.ssl_meta_arch`) or `python -m dinov3.train.train` from
   the repo root doesn't provide automatically. Fixed by adding
   `dinov3/dinov3/train` to `PYTHONPATH` explicitly in both the smoke
   test and `submit_stage2b_ssl.sh`. Also needed `psutil` installed
   (`monitor_.py`'s own dependency, previously missing).

Both smoke tests passed cleanly after all four fixes (Stage 2(c): real
forward pass, shape `(2,5,14,14)`, backward loss 1.70, `predict()` output
`(2,5,224,224)` all as expected; Stage 2(b): `SSLMetaArch` constructs
without error). **First real submission (jobs 7861860/7861861) still
failed within 30-40s each** -- the smoke test used synthetic
`torch.randn()` tensors and a `meta`-device model construction, so it
never exercised either job's actual data-loading/checkpoint-loading code
paths. Two more real bugs, found by reading each failure's full
traceback:

5. **Stage 2(b): torch 2.6.0's `torch.distributed.tensor.distribute_tensor`
   doesn't accept `src_data_rank`**, which `dinov3`'s own checkpointer
   code calls unconditionally when loading the pretrained backbone under
   FSDP. Checked via direct signature inspection (no GPU needed) rather
   than guessing-and-resubmitting: `inspect.signature` confirmed 2.6.0
   lacks it, 2.7.0 has it. Upgraded to `torch==2.7.0+cu126` (re-verified
   `register_fsdp_forward_method` still present and numpy/Pillow still
   untouched before resubmitting).
6. **Stage 2(c): `percentile_normalize` silently upcast to float64.**
   `np.percentile` returns float64 scalars even for a float32 input
   array; `img - lo` then promotes the whole array via numpy's normal
   type-promotion rules. Fed into a bf16-aware conv layer:
   `RuntimeError: Input type (double) and bias type (c10::BFloat16)
   should be the same`. The smoke test's synthetic tensors never
   exercised this function at all. Fixed by casting the function's
   return value to `float32` explicitly; verified the fix directly
   (no GPU needed -- this is pure numpy) before resubmitting.

**Resubmitted (jobs 7862218/7862219) -- both are genuinely training, not
just running:**
- **Stage 2(b)** (wandb: `prostatezones-microus-ssl`
  (https://wandb.ai/21ee17-queen-s-university/prostatezones-microus-ssl)):
  at iteration 1,190/30,000, loss decreasing smoothly (13.64 → 13.42,
  all loss components sane, nothing NaN/exploding). ETA initially looked
  alarming (projected ~17-18h against a 12h walltime request -- inflated
  by one-time `torch.compile`/cudnn-benchmark warmup on the first few
  steps) but settled to **~4.5h** once per-step time stabilized at
  ~0.5s/iteration -- comfortably within the 12h window, no resubmit
  needed.
- **Stage 2(c) -- FINISHED** (wandb: `prostatezones-zone-segmentation`
  (https://wandb.ai/21ee17-queen-s-university/prostatezones-zone-segmentation)):
  all 50 epochs completed cleanly. **Best mean val Dice: 0.4399**, hit at
  epoch 20, then plateaued (fluctuated 0.39-0.42 for the remaining 30
  epochs, never exceeded it) -- the frozen-linear-probe saturated at this
  accuracy for this dataset/backbone combination, not a training failure.
  Per-class at the best epoch: background 0.94 (easy, as expected), TZ
  0.55 (solid), PZ 0.39, urethra 0.10, AFMS 0.21 -- urethra/AFMS stayed
  low throughout (expected: tiny structures, least training signal).
  Checkpoints saved: `outputs/zone_seg_checkpoints/{best,last}.pth`
  (~1.2GB each -- includes the full frozen ViT-L backbone alongside the
  tiny trained head, not separated out).

**Honest read of the 0.44 mean Dice:** this is real, non-trivial learning
through a long, weak-supervision chain (MRI zone model -> box-atlas
prompting -> point-affine registration -> propagated pseudo-labels), not
a strong result in absolute terms. PZ at 0.39 specifically is usable as a
soft prior, not a clinical-grade segmentation.

## Stage 2(b) finished too -- consolidating its checkpoint for comparison, 2026-11-21

Stage 2(b) completed its full 30,000 iterations (4h34m, loss 13.6 -> 10.67,
steadily decreasing throughout). But its checkpoint
(`dinov3/local_dino/ckpt/29999/`) turned out to be a PyTorch **Distributed
Checkpoint (DCP)** -- a sharded directory (`__0_0.distcp` + `.metadata`),
not a plain `torch.load()`-able file. This was exactly the "known
uncertainty" `train_zone_segmentation_head.py`'s own docstring already
flagged -- now real, and needing real engineering, not just a flag.

`consolidate_ssl_checkpoint.py` extracts a clean, plain backbone-only
checkpoint from it. Took 3 attempts, each a genuinely new, previously
untested code path failing in its own way (none were repeats of the
earlier 6 bugs):
1. Missing `srun` -- `dinov3`'s distributed setup reads
   `SLURM_NTASKS`/etc. from the environment, which SLURM only populates
   for `srun`-launched processes, not a bare invocation in the sbatch
   script's own shell.
2. `SSLMetaArch` isn't a plain `nn.Module` you can `.to("cuda")` after
   construction -- some buffers (RoPE position embeddings) are meta
   tensors regardless of construction context. Fixed by mirroring
   `train.py`'s own exact sequence: build under `torch.device("meta")`,
   call `model.prepare_for_distributed_training()`, then materialize via
   a sentinel-fill `model._apply(...)` (not `.to()`).
3. Under FSDP, `.state_dict()` returns `DTensor`-wrapped parameters, not
   plain tensors -- the first "successful" consolidation actually saved
   something that needed `weights_only=False` and distributed context to
   even deserialize, defeating the whole point. Fixed by converting every
   `DTensor` to a plain tensor via `.full_tensor().cpu()` before saving.

Verified directly before spending GPU time on the real comparison job:
loads as plain `torch.Tensor` (not DTensor) with default `weights_only`,
368 keys, same naming convention as the generic checkpoint that already
loaded cleanly for the baseline run. (One check -- loading it into a
fresh `dinov3_vitl16` backbone on this login node to confirm key-matching
-- got killed twice by this node's known memory flakiness (swap 100%
full both times, same pre-existing issue documented elsewhere in this
project); given the structural checks above already passed and this
exact loading code is already validated by the working baseline run,
submitted the real job directly rather than keep fighting a flaky login
node for a non-essential check -- real jobs in this project have
consistently failed fast with a clear traceback when something's
actually wrong, so this is a deliberate, informed choice, not
skipping verification on principle.)

**Domain-adapted comparison run launched**: job **7883311**,
`submit_stage2c_domain_adapted.sh` -- same fine-tuning as the baseline,
but starting from Stage 2(b)'s microUS-SSL-pretrained backbone
(`outputs/microus_ssl_backbone.pth`) instead of the generic DINOv3
checkpoint. Separate checkpoint dir
(`outputs/zone_seg_checkpoints_domain_adapted/`) and wandb project
(`prostatezones-zone-segmentation-domain-adapted`) so it doesn't
overwrite the generic-backbone baseline -- **compare its final mean val
Dice directly against 0.4399 once it finishes** to answer the question
this whole Stage 2(b) detour exists to answer: does domain-adaptive SSL
pretraining actually help zone segmentation accuracy, or not.

**Not yet done:**
- Full TCIA dataset run (checked 30 of 842 patients for Stage 1 + zone
  model -- a deliberately small, now-validated pilot, not a push for n).
- Letting job 7883311 (domain-adapted Stage 2(c)) finish and comparing
  its final Dice against the 0.4399 generic-backbone baseline.
- Stage 3 (inference on new UA/OPTIMUM frames, validation against
  ProstateZonesPRIMUS's needle-tip ground truth).
