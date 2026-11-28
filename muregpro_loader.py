"""Shared loaders for the mu-RegPro challenge dataset (Zenodo 8004388,
`/datasets/exactvu_pca/mu-regpro/`) -- paired, expert-annotated prostate
MRI + TRUS, used here as an independent, biopsy-point-free validation set
(real paired MR/US landmarks) for both the `gmm_fem` branch and the
US-multiGradICON reproduction (`muregpro_rigid_init.py` /
`unigradicon_finetune/`).

Confirmed directly (not assumed): all volumes in both `mr_images` and
`us_images` share one axis-aligned 0.8mm-isotropic grid per modality,
origin (0,0,0), direction diag(-1,-1,1) (an LPS/RAS-style axis flip, not a
general rotation) -- same for every case checked. `vox_to_phys_affine`
builds the voxel(index, x,y,z order)->physical affine from exactly this
information (spacing * direction, translated by origin), verified below
against SimpleITK's own `TransformContinuousIndexToPhysicalPoint` rather
than assumed correct from the formula alone.

Each `*_labels.nii.gz` is `(6,Z,Y,X)`: channel 0 is the whole-gland mask;
channels 1-5 are 5 indexed anatomical landmarks, confirmed (2026-11-26,
see CONTINUE_HERE.md) to be matched between MR and US by per-channel voxel
count correlation across cases -- not from any shipped documentation (none
exists in this dataset's own directory).
"""
import glob
import os

import numpy as np
import SimpleITK as sitk

sitk.ProcessObject.SetGlobalWarningDisplay(False)
# This login node's thread/process limits make ITK's internal multithreading
# segfault (confirmed directly: sitk.Resample crashes with the default
# thread count, succeeds forced to 1) -- same RLIMIT_NPROC-flavored
# flakiness already seen elsewhere in this project (OpenBLAS pthread_create
# failures in the exploratory notebooks). Single-threaded ITK is still fast
# enough for this dataset's small (~1-2M voxel) volumes.
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

ROOT = "/datasets/exactvu_pca/mu-regpro"
N_LANDMARK_CHANNELS = 5  # labels channels 1-5; channel 0 is the gland mask


def list_cases(split):
    files = sorted(glob.glob(f"{ROOT}/{split}/mr_images/*.nii.gz"))
    return [os.path.basename(f)[: -len(".nii.gz")] for f in files]


def vox_to_phys_affine(img):
    """sitk.Image -> 4x4 affine mapping homogeneous voxel index [x,y,z,1]
    (ITK axis order, matching img.TransformIndexToPhysicalPoint) to physical
    mm. Built from spacing/direction/origin directly, not derived from the
    numpy (Z,Y,X) array order -- callers must flip index order themselves
    when going from a (Z,Y,X) array index to this affine's input."""
    spacing = np.array(img.GetSpacing())
    direction = np.array(img.GetDirection()).reshape(3, 3)
    origin = np.array(img.GetOrigin())
    affine = np.eye(4)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin
    return affine


def load_image(case_id, split, category):
    """category: 'mr_images' | 'us_images'. Returns (array (Z,Y,X) float32,
    sitk.Image, affine)."""
    img = sitk.ReadImage(f"{ROOT}/{split}/{category}/{case_id}.nii.gz")
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    return arr, img, vox_to_phys_affine(img)


def load_labels(case_id, split, category):
    """category: 'mr_labels' | 'us_labels'. Returns (array (6,Z,Y,X) uint8,
    sitk.Image, affine). affine is for the 3D (Z,Y,X) grid shared by every
    channel."""
    img = sitk.ReadImage(f"{ROOT}/{split}/{category}/{case_id}.nii.gz")
    arr = sitk.GetArrayFromImage(img)
    # 4D image: affine/spacing describe the 3D sub-grid, so build it from a
    # same-case *_images file instead of the 4D label file directly.
    ref_category = "mr_images" if category == "mr_labels" else "us_images"
    ref_img = sitk.ReadImage(f"{ROOT}/{split}/{ref_category}/{case_id}.nii.gz")
    return arr, img, vox_to_phys_affine(ref_img)


def gland_mask(case_id, split, modality):
    """modality: 'mr' | 'us'. Returns (mask (Z,Y,X) bool, affine)."""
    arr, _, affine = load_labels(case_id, split, f"{modality}_labels")
    return arr[0] > 0, affine


def landmark_centroids_phys(case_id, split, modality):
    """modality: 'mr' | 'us'. Returns dict {channel (1..5): (3,) physical mm
    point, or absent if that landmark has no voxels for this case}. Centroid
    of each channel's nonzero voxels, converted (Z,Y,X) array index ->
    (x,y,z) ITK index -> physical mm via `affine`."""
    arr, _, affine = load_labels(case_id, split, f"{modality}_labels")
    out = {}
    for ch in range(1, N_LANDMARK_CHANNELS + 1):
        zyx = np.argwhere(arr[ch] > 0)
        if len(zyx) == 0:
            continue
        centroid_zyx = zyx.mean(axis=0)  # (z,y,x), continuous
        xyz = centroid_zyx[::-1]  # -> (x,y,z) ITK order
        phys = (affine @ np.append(xyz, 1.0))[:3]
        out[ch] = phys
    return out


if __name__ == "__main__":
    # Self-check: vox_to_phys_affine must agree with sitk's own transform.
    img = sitk.ReadImage(f"{ROOT}/train/mr_images/case000001.nii.gz")
    affine = vox_to_phys_affine(img)
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx_xyz = rng.uniform(0, 100, size=3)
        expected = np.array(img.TransformContinuousIndexToPhysicalPoint(idx_xyz.tolist()))
        got = (affine @ np.append(idx_xyz, 1.0))[:3]
        assert np.allclose(expected, got, atol=1e-4), (expected, got)
    print("vox_to_phys_affine matches sitk.TransformContinuousIndexToPhysicalPoint on 20 random points")

    # Self-check: landmark centroid extraction runs and looks sane for one case.
    mr_lm = landmark_centroids_phys("case000001", "train", "mr")
    us_lm = landmark_centroids_phys("case000001", "train", "us")
    print(f"case000001: MR landmarks present {sorted(mr_lm)}, US landmarks present {sorted(us_lm)}")
    for ch in sorted(set(mr_lm) & set(us_lm)):
        print(f"  ch{ch}: MR={mr_lm[ch].round(1)} US={us_lm[ch].round(1)}")
