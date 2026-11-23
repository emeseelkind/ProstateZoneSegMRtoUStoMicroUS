"""Loaders for TCIA-Prostate-MR-US-Fusion (/datasets/exactvu_pca/TCIA-Prostate-MR-US-Fusion).

Every volume here is returned as (array, affine) where `affine` is a 4x4
matrix mapping homogeneous voxel index (i, j, k, 1) -- in the array's own
(dim0, dim1, dim2) axis order -- to physical (X, Y, Z, 1) mm in that
series' own coordinate frame. MR-space and US-space affines are NOT the
same frame; that's exactly the registration problem this project exists
to solve.

MR space: read directly from the dataset's own DICOM SEG objects via
highdicom, which already carries correct per-frame geometry -- no need to
rasterize anything ourselves.

US space: the README (`/datasets/exactvu_pca/TCIA-Prostate-MR-US-Fusion/README.md`)
documents that these DICOM US volumes carry no position/orientation/frame
of reference at all, and that PixelSpacing is often missing or disagrees
with the real voxel size -- so position must be reconstructed from the
private Eigen VoxelSize tag (1129,1016) plus the README's own
empirically-validated axis mapping (checked by them against the US
prostate surfaces, "no systematic offset ... in all three planes"):
    frame = c[0] - Y/s,   row = c[1] + X/s,   col = c[2] - Z/s
with s = VoxelSize, c = (shape - 1) / 2. Inverted here into a forward
affine (voxel -> physical) below. There's no ready-made US-space prostate
mask (no SEG under the US study folders -- checked directly, confirmed
absent for patient 0001); the US-space surface only exists as an STL in
`tcia_originals/STLs/`, named by series UID, so it's rasterized onto the
US voxel grid via that affine.
"""
import os
import numpy as np
import pydicom
import highdicom as hd
import trimesh

ROOT = "/datasets/exactvu_pca/TCIA-Prostate-MR-US-Fusion"
DICOM_ROOT = os.path.join(ROOT, "dicom")
STL_ROOT = os.path.join(ROOT, "tcia_originals", "STLs")


def _find_series_dir(patient_id, series_uid):
    """Locate a series' DICOM folder (named `<MODALITY>_<seriesUID>`) under
    a patient's (unknown in advance) study-UID subfolder."""
    patient_root = os.path.join(DICOM_ROOT, patient_id)
    for study_uid in os.listdir(patient_root):
        study_dir = os.path.join(patient_root, study_uid)
        if not os.path.isdir(study_dir):
            continue
        for name in os.listdir(study_dir):
            if name.endswith(series_uid):
                return os.path.join(study_dir, name)
    raise FileNotFoundError(f"series {series_uid} not found under {patient_root}")


def _find_seg_for_series(patient_id, mr_series_uid, segment_label):
    """Find the SEG series (under the same study as `mr_series_uid`) whose
    single segment's label matches `segment_label` ('Prostate' or a lesion
    label), and that references `mr_series_uid`."""
    patient_root = os.path.join(DICOM_ROOT, patient_id)
    for study_uid in os.listdir(patient_root):
        study_dir = os.path.join(patient_root, study_uid)
        if not os.path.isdir(study_dir):
            continue
        for name in os.listdir(study_dir):
            if not name.startswith("SEG_"):
                continue
            seg_dir = os.path.join(study_dir, name)
            fpath = os.path.join(seg_dir, os.listdir(seg_dir)[0])
            seg = hd.seg.segread(fpath)
            try:
                ref = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
            except Exception:
                ref = None
            labels = [s.SegmentLabel for s in seg.SegmentSequence]
            if ref == mr_series_uid and segment_label in labels:
                return seg
    raise FileNotFoundError(
        f"no SEG with segment '{segment_label}' referencing MR series "
        f"{mr_series_uid} found for {patient_id}"
    )


def load_mr_mask(patient_id, mr_series_uid, segment_label="Prostate"):
    """Returns (array[Z,Y,X] bool, affine 4x4) for an MR-space structure
    ('Prostate' or a lesion label like 'Lesion 1'), straight from the
    dataset's own SEG DICOM (already correctly rasterized by TCIA)."""
    seg = _find_seg_for_series(patient_id, mr_series_uid, segment_label)
    labels = [s.SegmentLabel for s in seg.SegmentSequence]
    seg_number = labels.index(segment_label) + 1
    vol = seg.get_volume(combine_segments=False, segment_numbers=[seg_number])
    array = vol.array[..., 0] > 0
    return array, vol.affine


def load_mr_volume(patient_id, mr_series_uid):
    """Returns (array[Z,Y,X] float, affine 4x4) for the raw MR image
    volume (not a mask).

    A hand-derived affine from SimpleITK's `ImageSeriesReader` (GetSpacing/
    GetDirection/GetOrigin, manually un-permuted from sitk's (X,Y,Z) axis
    convention to this module's (Z,Y,X) array order) was tried first and
    found WRONG by direct empirical check: per-slice mean intensity under
    the (independently validated) prostate mask was inconsistent between
    the as-read and Z-flipped orientations (bright at one mask edge,
    dark at the other, in both orientations) -- a sign of a real
    convention bug, not just a simple axis flip. Using highdicom's own
    `get_volume_from_series` instead (same geometry machinery already
    validated for the SEG masks) avoids re-deriving DICOM spatial
    conventions by hand a second time.
    """
    series_dir = _find_series_dir(patient_id, mr_series_uid)
    files = [os.path.join(series_dir, f) for f in os.listdir(series_dir) if f.endswith(".dcm")]
    datasets = [pydicom.dcmread(f) for f in files]
    vol = hd.get_volume_from_series(datasets)
    array = vol.array.astype(np.float32)
    return array, vol.affine


def load_us_volume(patient_id, us_series_uid):
    """Returns (array[frame,row,col] float, affine 4x4, voxel_size_mm) for
    a raw US multi-frame DICOM, with geometry reconstructed per the
    README's validated VoxelSize-based axis mapping (see module docstring)."""
    series_dir = _find_series_dir(patient_id, us_series_uid)
    fname = [f for f in os.listdir(series_dir) if f.endswith(".dcm")][0]
    ds = pydicom.dcmread(os.path.join(series_dir, fname))
    array = ds.pixel_array
    if array.ndim == 4:  # (frames, rows, cols, channels) for color/RGB US
        array = array.mean(axis=-1)
    s = float(ds[0x1129, 0x1016].value)
    shape = array.shape  # (frames, rows, cols)
    c0, c1, c2 = [(n - 1) / 2.0 for n in shape]
    # Inverting frame = c0 - Y/s, row = c1 + X/s, col = c2 - Z/s:
    #   X = s*(row - c1),  Y = s*(c0 - frame),  Z = s*(c2 - col)
    affine = np.array([
        [0,  s, 0, -s * c1],
        [-s, 0, 0,  s * c0],
        [0,  0, -s, s * c2],
        [0,  0, 0,  1],
    ])
    return array, affine, s


def _find_us_space_stl(patient_id, us_series_uid, surface_name="ProstateSurface"):
    fname = f"{patient_id}-{surface_name}-seriesUID-{us_series_uid}.STL"
    fpath = os.path.join(STL_ROOT, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(fpath)
    return fpath


def load_us_prostate_mask(patient_id, us_series_uid, us_shape, us_affine, voxel_size_mm,
                           raster_pitch_mm=0.5):
    """Rasterizes the US-space prostate STL (`tcia_originals/STLs`, the
    only place a US-space prostate surface exists -- no DICOM SEG is
    stored for the US studies, confirmed absent) onto the given US voxel
    grid.

    Uses `mesh.voxelized(pitch).fill()` (a fast boundary-rasterize +
    flood-fill) rather than per-voxel `mesh.contains()` queries -- tested
    directly: `contains()` runs at ~0.27ms/point, so the ~23M candidate
    points in this mesh's own bounding box would take over an hour and
    got killed by the login node's limits well before finishing (not an
    OOM: isolated timing showed it's simply too slow at that query count).
    `voxelized().fill()` rasterizes the whole mesh in ~10s; its own voxel
    grid is then just nearest-neighbor resampled onto our target US grid
    via plain affine/index arithmetic (fast, no per-point geometry test).

    Voxelizing at the full US voxel size (0.178mm) OOM-killed for a
    larger patient (0003: ~62x58x56mm bounds -> ~36M-voxel grid) even
    before the fill step -- trimesh's surface voxelization itself scales
    badly, not just the final grid. Rasterizing at a coarser
    `raster_pitch_mm` (default 0.5mm -- still far finer than any
    anatomically meaningful boundary uncertainty here) then
    nearest-neighbor resampling onto the full-resolution target grid
    keeps this bounded regardless of gland/FOV size.
    """
    stl_path = _find_us_space_stl(patient_id, us_series_uid)
    mesh = trimesh.load(stl_path)
    vg = mesh.voxelized(pitch=raster_pitch_mm).fill()
    inv_vg_transform = np.linalg.inv(vg.transform)
    vg_shape = np.array(vg.shape)

    # One frame (slice) at a time, not the whole 227x360x360 grid at once
    # -- building the full index/physical-coordinate arrays for all ~29M
    # voxels in one shot got killed on the login node (plain memory
    # pressure from several ~700MB-1GB intermediate arrays), even though
    # the actual per-point work here is cheap index arithmetic.
    frames, rows, cols = us_shape
    half = rows // 2
    row_chunks = [(0, half), (half, rows)] if half > 0 else [(0, rows)]
    mask = np.zeros(us_shape, dtype=bool)
    for f in range(frames):
        for r0, r1 in row_chunks:
            ri, ci = np.meshgrid(np.arange(r0, r1), np.arange(cols), indexing="ij")
            ri_flat, ci_flat = ri.ravel(), ci.ravel()
            idx = np.stack([
                np.full(ri_flat.shape, f), ri_flat, ci_flat, np.ones(ri_flat.shape),
            ])
            phys = us_affine @ idx
            vg_idx = np.round((inv_vg_transform @ phys)[:3]).astype(int)
            in_bounds = np.all((vg_idx >= 0) & (vg_idx < vg_shape[:, None]), axis=0)
            slice_mask = np.zeros(ri_flat.shape, dtype=bool)
            valid = vg_idx[:, in_bounds]
            slice_mask[in_bounds] = vg.matrix[valid[0], valid[1], valid[2]]
            mask[f, r0:r1, :] = slice_mask.reshape(r1 - r0, cols)
    return mask


def load_biopsy_points(patient_id):
    """Returns a DataFrame of this patient's cores with tip/base
    coordinates in both MRI and US space, straight from biopsy.xlsx."""
    import pandas as pd
    df = pd.read_excel(os.path.join(ROOT, "spreadsheets", "biopsy.xlsx"))
    sub = df[df["Patient Number"] == patient_id].copy()
    return sub.reset_index(drop=True)
