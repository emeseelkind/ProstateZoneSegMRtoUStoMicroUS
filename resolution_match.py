"""Image-processing attempt at the MHz/resolution gap between the Stage
2(c) model's training domain (Artemis 3D TRUS, Hitachi C41V convex probe,
confirmed acoustic working frequency 6.5MHz) and OPTIMUM/ExactVu's real
microUS (confirmed EV29L linear probe, 25MHz, from acquisition_metadata.json).

This does NOT retrain anything -- it degrades a real microUS frame's
*effective resolution* at test time to approximately match what the
model actually learned from, before feeding it in. Rationale: axial/
lateral ultrasound resolution scales with wavelength (~1-2 wavelengths),
and wavelength = speed_of_sound / frequency, so the ~3.8x frequency gap
(25MHz vs 6.5MHz) is a ~3.8x difference in physical resolution cell size
-- baked into the acquisition physics, not fixable by picking a
different crop or axis (see `extract_us_slices.py`'s `--axis` option,
which addresses FOV *shape*, a separate and likely smaller issue).

The blur amount needed is computed in QUADRATURE (sigma_add = sqrt(
sigma_target^2 - sigma_source^2)), not applied as the full target sigma,
because the microUS image is already blurred by its OWN (much smaller)
point-spread function -- adding the full target sigma would double-count
that and over-blur.

Speed of sound 1540 m/s is the standard soft-tissue value used
throughout clinical ultrasound (not measured per-image here).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

SPEED_OF_SOUND_M_S = 1540.0
FWHM_TO_SIGMA = 2 * np.sqrt(2 * np.log(2))


def wavelength_mm(freq_mhz):
    return SPEED_OF_SOUND_M_S * 1000.0 / (freq_mhz * 1e6)


def resolution_sigma_mm(freq_mhz):
    """Approximates the resolution cell's Gaussian-equivalent sigma as
    one wavelength's FWHM. A rough rule of thumb (real PSFs depend on
    pulse length, aperture, focusing), but the only free parameter here
    is a ratio between two probes at known frequencies, so the rule of
    thumb's constant mostly cancels out."""
    return wavelength_mm(freq_mhz) / FWHM_TO_SIGMA


def match_resolution(img, pixel_size_mm, source_freq_mhz=25.0, target_freq_mhz=6.5):
    """Blurs `img` (2D array, any numeric dtype) so its effective
    resolution approximates `target_freq_mhz`'s, given it was actually
    acquired at `source_freq_mhz`. Returns a float array, same shape,
    same dtype range as input (no clipping applied -- caller's choice)."""
    sigma_target = resolution_sigma_mm(target_freq_mhz)
    sigma_source = resolution_sigma_mm(source_freq_mhz)
    sigma_add_mm = np.sqrt(max(sigma_target ** 2 - sigma_source ** 2, 0.0))
    sigma_add_px = sigma_add_mm / pixel_size_mm
    return gaussian_filter(img.astype(np.float32), sigma=sigma_add_px)


if __name__ == "__main__":
    px = 1.0 / 29.7743055555556  # UA_annotated_capsule_v0's own pixelsPerMm
    sigma_add_px = np.sqrt(resolution_sigma_mm(6.5) ** 2 - resolution_sigma_mm(25.0) ** 2) / px
    print(f"wavelength @6.5MHz = {wavelength_mm(6.5):.4f}mm, @25MHz = {wavelength_mm(25.0):.4f}mm, "
          f"ratio = {wavelength_mm(6.5) / wavelength_mm(25.0):.3f}")
    print(f"UA pixel size = {px:.5f}mm, additive blur sigma = {sigma_add_px:.2f}px")
