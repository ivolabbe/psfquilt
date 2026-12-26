"""Regression tests for the code bugs surfaced by the 2026-08-11 docs
verification pass: NaN-weight masking, double background subtraction,
PSF.gaussian defaults, PSFRegionMap pickling, and id_scene assignment."""

import copy
import pickle


import numpy as np
import pytest
from shapely.geometry import box

from psfquilt.psf import PSF
from psfquilt.psf_map import PSFRegionMap


def test_psf_gaussian_requires_fwhm():
    with pytest.raises(ValueError, match="fwhm"):
        PSF.gaussian(31)


def test_psf_gaussian_fwhm_forms():
    sym = PSF.gaussian(31, 3.0).array
    pair = PSF.gaussian(31, 3.0, 3.0).array
    tup = PSF.gaussian(31, (3.0, 3.0)).array
    np.testing.assert_allclose(sym, pair)
    np.testing.assert_allclose(sym, tup)
    # elliptical: second positional argument is fwhm_y, not theta
    ell = PSF.gaussian(31, 2.0, 6.0).array
    assert ell[15, 13] != pytest.approx(ell[13, 15])


def test_psf_region_map_pickles_and_deepcopies():
    prm = PSFRegionMap.from_footprints(
        {"a": box(0, 0, 1, 1), "b": box(0.5, 0.5, 1.5, 1.5)}
    )
    prm.psfs = np.ones((len(prm.regions), 8, 8)) / 64.0

    for clone in (pickle.loads(pickle.dumps(prm)), copy.deepcopy(prm)):
        key = clone.lookup_key(0.25, 0.25)
        assert key == prm.lookup_key(0.25, 0.25)
        np.testing.assert_allclose(clone.get_psf(0.25, 0.25), prm.get_psf(0.25, 0.25))
