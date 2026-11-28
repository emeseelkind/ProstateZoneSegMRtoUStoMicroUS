"""True 3D volume rendering (not just 2D slices) of a mu-RegPro US case --
exactly ONE volume, ONE modality (US only, never MRI), via plotly's
go.Volume -- genuine opacity-based volumetric rendering of the full 3D
array, not a flat slice or a surface mesh.

Moved out of explore_mu_regpro_slices.ipynb: go.Volume needs the full
flattened x/y/z/value arrays for every voxel in its JSON spec regardless
of how few surfaces actually get rendered, which bloated that notebook
to 19MB+ per figure. Run standalone instead; writes an interactive HTML
file you can open directly in a browser (drag to rotate).

Defaults to --downsample 2 (not 1): the full-resolution US volume
(81x118x88, ~840k voxels) produced a ~23MB HTML file that failed to load
in a browser -- downsampling by 2 cuts voxel count ~8x, which is the fix
for that, not just a modality swap.
"""
import argparse

import numpy as np
import plotly.graph_objects as go
import SimpleITK as sitk

sitk.ProcessObject.SetGlobalWarningDisplay(False)
MU_REGPRO_ROOT = "/datasets/exactvu_pca/mu-regpro"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--case-id", default="case000001")
    ap.add_argument("--downsample", type=int, default=2,
                     help="take every Nth voxel per axis -- cuts file size ~N^3x; "
                          "default 2 because the full-res US volume's HTML (~23MB) failed to load in a browser")
    ap.add_argument("--out", default="outputs/3d_volume_render_us.html")
    args = ap.parse_args()

    # US only -- exactly one modality, one case, one go.Volume trace below.
    vol = sitk.GetArrayFromImage(
        sitk.ReadImage(f"{MU_REGPRO_ROOT}/{args.split}/us_images/{args.case_id}.nii.gz")
    ).astype(np.float32)  # (Z,Y,X)
    if args.downsample > 1:
        vol = vol[::args.downsample, ::args.downsample, ::args.downsample]
    nz, ny, nx = vol.shape
    print(f"{args.case_id}: rendering US volume, {nz}x{ny}x{nx} voxels ({nz*ny*nx:,} total)")

    Zc, Yc, Xc = np.mgrid[0:nz, 0:ny, 0:nx]

    fig = go.Figure(data=[go.Volume(
        x=Xc.flatten(), y=Yc.flatten(), z=Zc.flatten(),
        value=vol.flatten(),
        isomin=float(np.percentile(vol, 20)),  # skip near-empty background voxels
        isomax=float(vol.max()),
        opacity=0.08,
        surface_count=12,
        colorscale="Gray",
    )])  # exactly one trace -- one volume rendered, nothing else
    fig.update_layout(
        title=f"{args.case_id} US: true 3D volume render ({nz}x{ny}x{nx} voxels)",
        scene=dict(aspectmode="data", xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
        width=700, height=600,
    )
    # include_plotlyjs="cdn" references the JS library from a CDN link instead
    # of embedding it inline -- the inline-embedded library was ~5MB by itself,
    # completely dwarfing the actual voxel data (downsampling further barely
    # moved the file size at all, confirming this directly). Needs internet
    # access when you open the file, but that's true for virtually any setup.
    fig.write_html(args.out, include_plotlyjs="cdn")
    print(f"saved {args.out} -- open in a browser to view/rotate")


if __name__ == "__main__":
    main()
