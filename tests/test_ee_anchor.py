"""PSF stamps on the absolute scale of the JWST encircled-energy reference.

A stamp sum is used as the fraction of a point source's light inside the stamp.
stpsf's own scale depends on the field of view a MIRI grid was computed on, so
the stamps of a band are tied to the encircled-energy curve of the CRDS
aperture corrections with one factor (`psf.ee_anchor`). What has to hold: the
factor does not depend on the scale the stamps come in on, it is applied once,
it can be undone, it is recorded, and the totals of a finished fit follow it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from psfquilt import ee_anchor

PSF_DIR = Path(__file__).resolve().parents[1] / "data" / "PSF"
PSCALE = 0.08
PATTERN = r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4"
def _stamp(fwhm: float = 0.30, size: int = 50, halo: float = 0.15) -> np.ndarray:
    """A core and a wide halo on a ``size`` pixel stamp, unit sum."""
    y, x = np.indices((size, size)) - (size - 1) / 2.0
    r = np.hypot(x, y) * PSCALE
    psf = np.exp(-0.5 * (r / (fwhm / 2.355)) ** 2) + halo * np.exp(-r / 0.8) * 1e-2
    return psf / psf.sum()


# ---------------------------------------------------------------- the reference
def test_reference_holds_the_crds_curves_and_says_where_they_are_from():
    table = ee_anchor.load_reference()
    miri = set(table["band"][table["instrument"] == "MIRI"])
    assert {"F560W", "F770W", "F1000W", "F1130W", "F1280W", "F1500W", "F1800W", "F2100W", "F2550W"} <= miri
    assert len(set(table["band"][table["instrument"] == "NIRCAM"])) == 29

    radius, ee, source = ee_anchor.reference_curve("MIRI", "F770W")
    # jwst_miri_apcorr_0014: 70% inside 4.2166 pixels, 80% inside 8.9222, at 0.11 arcsec a pixel
    assert source == "jwst_miri_apcorr_0014.fits"
    np.testing.assert_allclose(radius[ee == 0.7], 0.463826, atol=1e-5)
    np.testing.assert_allclose(radius[ee == 0.8], 0.981437, atol=1e-5)

    for instrument, band in {(str(i), str(b)) for i, b in zip(table["instrument"], table["band"])}:
        radius, ee, _ = ee_anchor.reference_curve(instrument, band)
        assert np.all(np.diff(radius) > 0), (instrument, band)
        # the table is kept as CRDS has it: jwst_nircam_apcorr_0005 steps down by 0.3% at
        # 32 pixels in F322W2, the one place where a curve does not rise
        steps_down = np.flatnonzero(np.diff(ee) <= 0)
        assert steps_down.size == (1 if (instrument, band) == ("NIRCAM", "F322W2") else 0), (instrument, band)

    for instrument in ("MIRI", "NIRCAM"):
        origin = table.meta["sources"][instrument]
        assert origin["crds_file"].startswith(f"jwst_{instrument.lower()}_apcorr_")
        assert origin["url"].endswith(origin["crds_file"]) and len(origin["sha256"]) == 64
        assert origin["pedigree"] and origin["author"] and origin["history"]


def test_nircam_reference_reaches_the_edge_of_a_four_arcsec_stamp():
    radius, ee, _ = ee_anchor.reference_curve("NIRCAM", "F444W")
    assert radius.max() > 2.0
    # 31 long-wavelength pixels of 0.063 arcsec is the largest tabulated radius inside 2 arcsec
    assert np.isclose(radius[radius <= 2.0].max(), 31 * 0.063)


def test_band_from_pattern():
    assert ee_anchor.band_from_pattern(r"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4") == ("NIRCAM", "F444W")
    assert ee_anchor.band_from_pattern(PATTERN) == ("MIRI", "F770W")
    assert ee_anchor.band_from_pattern("STDPSF_NRCA1_F150W2_GRID25_OS4") == ("NIRCAM", "F150W2")
    assert ee_anchor.band_from_pattern("PSF_HST_F160W") is None


# ---------------------------------------------------------------- the measurement
def test_anchor_is_the_largest_reference_radius_inside_the_stamp():
    assert np.isclose(ee_anchor.measure_anchor(_stamp(), PSCALE, "MIRI", "F770W").radius, 0.981437, atol=1e-5)
    # a stamp of 1.6 arcsec does not hold the 80% radius: the 70% radius is the anchor
    small = ee_anchor.measure_anchor(_stamp(size=20), PSCALE, "MIRI", "F770W")
    assert np.isclose(small.radius, 0.463826, atol=1e-5) and small.ee_ref == 0.7
    with pytest.raises(ValueError, match="smaller than the smallest reference radius"):
        ee_anchor.measure_anchor(_stamp(size=2), PSCALE, "MIRI", "F770W")
    with pytest.raises(KeyError, match="no encircled-energy reference"):
        ee_anchor.measure_anchor(_stamp(), PSCALE, "MIRI", "F999W")


@pytest.mark.parametrize("factor", [0.5, 0.9, 1.0, 1.04, 3.0])
def test_scaled_stamps_hold_the_reference_whatever_scale_they_came_on(factor):
    stamp = _stamp()
    unit = ee_anchor.measure_anchor(stamp, PSCALE, "MIRI", "F770W")
    anchor = ee_anchor.measure_anchor(factor * stamp, PSCALE, "MIRI", "F770W")

    np.testing.assert_allclose(anchor.scale * factor, unit.scale, rtol=1e-12)
    inside = ee_anchor.stamp_ee(anchor.scale * factor * stamp, PSCALE, [anchor.radius])[0, 0]
    np.testing.assert_allclose(inside, 0.8, rtol=1e-12)
    # on the reference already: nothing left to do
    again = ee_anchor.measure_anchor(anchor.scale * factor * stamp, PSCALE, "MIRI", "F770W")
    np.testing.assert_allclose(again.scale, 1.0, rtol=1e-12)


def test_one_factor_for_the_band_keeps_the_differences_between_stamps():
    stamps = np.stack([_stamp(0.28), _stamp(0.30), _stamp(0.32)])
    anchor = ee_anchor.measure_anchor(stamps, PSCALE, "MIRI", "F770W")
    per_stamp = ee_anchor.stamp_ee(stamps, PSCALE, [anchor.radius])[:, 0]
    assert anchor.n_stamps == 3
    np.testing.assert_allclose(anchor.ee_stamp, np.median(per_stamp))
    np.testing.assert_allclose(anchor.scale * np.median(per_stamp), 0.8)


def test_field_of_view_of_the_stpsf_grid_no_longer_matters():
    """The case that led here: F770W grids of 8 and 30 arcsec differ by 4% in the 4 arcsec box."""
    files = [PSF_DIR / f"STDPSF_MIRI_F770W_FOV{fov}_GRID{grid}_OS4.fits" for fov, grid in ((8, 1), (30, 3))]
    if not all(f.exists() for f in files):
        pytest.skip("the two F770W grids are not on this machine")
    raw, anchored = [], []
    for path in files:
        header = fits.getheader(path)
        plane = fits.getdata(path).astype(float)[0] / header["OVERSAMP"] ** 2
        pixel = header["FOV"] / plane.shape[0]
        half = int(round(2.0 / pixel))
        mid = plane.shape[0] // 2
        stamp = plane[mid - half:mid + half, mid - half:mid + half]
        raw.append(stamp.sum())
        anchored.append(ee_anchor.measure_anchor(stamp, pixel, "MIRI", "F770W").scale * stamp.sum())
    assert raw[0] / raw[1] > 1.03
    np.testing.assert_allclose(anchored[0], anchored[1], rtol=3e-3)
