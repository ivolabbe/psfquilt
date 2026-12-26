"""The model PSF is drizzled with the pixfrac and kernel of the mosaic, and neither is assumed.

The A2744 MIRI mosaics carry no PIXFRAC and no KERNEL card. Their model PSFs were drizzled with a silent
default of 0.75, while the delivered mosaics say 1.0: point sources 2.3% (F560W) to 0.1% (F2550W) low.
"""
from __future__ import annotations

import logging

import numpy as np
from astropy.io import fits
from shapely.geometry import Polygon

from psfquilt.psf import DrizzlePSF
from test_psf import _FakeEffectivePSF, _make_test_wcs


class _NarrowEPSF(_FakeEffectivePSF):
    """A Gaussian ePSF of 0.2" FWHM on 0.11" pixels, about F560W."""

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None):
        return np.exp(-0.5 * (dx**2 + dy**2) / 0.77**2).astype(np.float32) / (2 * np.pi * 0.77**2)


def _variance(stamp: np.ndarray) -> float:
    """Second moment along x [pixel^2]: a wider drop makes a wider PSF."""
    x = np.arange(stamp.shape[1]) - (stamp.shape[1] - 1) / 2
    prof = stamp.sum(axis=0)
    return float((prof * x**2).sum() / prof.sum())


def _write_mosaics(root, **cards) -> dict:
    """hi.fits (40 mas, 0.75) and lo.fits (80 mas, with ``cards``) under nine dithered 0.11" exposures.

    With one exposure every output pixel is a mean over the same few input pixels, whatever the pixfrac.
    """
    for name, size, pscale, extra in (("hi", 128, 0.04, {"KERNEL": "square", "PIXFRAC": 0.75}),
                                      ("lo", 64, 0.08, cards)):
        hdr = _make_test_wcs(size=size, pscale=pscale).to_header()
        hdr.update(extra)
        fits.writeto(root / f"{name}.fits", np.zeros((size, size), np.float32), hdr, overwrite=True)
    wcs = {}
    for i in range(9):
        flt = _make_test_wcs(size=48, pscale=0.11)
        flt.wcs.crpix += np.array([i % 3, i // 3]) / 3
        flt.expweight = 1.0
        wcs[(f"synthetic{i}_flt.fits", 1)] = flt
    return (list(wcs), wcs, {k: Polygon(w.calc_footprint()) for k, w in wcs.items()},
            {k: fits.Header() for k in wcs})


def _dpsf(root, info, **kw) -> DrizzlePSF:
    return DrizzlePSF(driz_image=str(root / "lo.fits"), info=info, epsf_obj=_NarrowEPSF(),
                      grid_image=str(root / "hi.fits"), **kw)


def _stamp(dpsf: DrizzlePSF) -> np.ndarray:
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(63.5, 63.5))
    return dpsf.get_psf_radec([(ra, dec)], filter="TEST", size=24)[0]


def test_given_pixfrac_equals_the_card_and_goes_before_it(tmp_path, caplog):
    info = _write_mosaics(tmp_path, KERNEL="square", PIXFRAC=1.0)
    from_card = _stamp(_dpsf(tmp_path, info))
    with caplog.at_level(logging.WARNING, logger="psfquilt.psf"):
        narrow = _stamp(_dpsf(tmp_path, info, pixfrac=0.75))
    assert "PIXFRAC=0.75 as configured; the mosaic header says 1.0" in caplog.text

    info = _write_mosaics(tmp_path)
    np.testing.assert_array_equal(_stamp(_dpsf(tmp_path, info, kernel="square", pixfrac=1.0)), from_card)
    np.testing.assert_array_equal(_stamp(_dpsf(tmp_path, info, kernel="square", pixfrac=0.75)), narrow)
    assert _variance(narrow) < 0.97 * _variance(from_card)
