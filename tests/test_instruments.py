"""Every instrument that stpsf models: names of exposures, grids per detector, the right way round."""
from types import SimpleNamespace

import numpy as np
import pytest
import stpsf

from psfquilt.jwst_psf import default_fov_arcsec
from psfquilt.psf import DrizzlePSF
from psfquilt.psf_factory import BACKENDS, PSFFactory, _detect_telescope
from psfquilt.psf_map import PSFRegionMap

FILES = [  # exposure, telescope, instrument, detector
    ("jw01837001001_06101_00002_nrcalong_rate.fits", "JWST", "NIRCAM", "NRCA5"),
    ("jw01837001001_06101_00002_nrcb3_rate.fits", "JWST", "NIRCAM", "NRCB3"),
    ("jw01837001001_06101_00002_mirimage_rate.fits", "JWST", "MIRI", "MIRI"),
    ("jw01324001001_03101_00001_nis_rate.fits", "JWST", "NIRISS", "NIS"),
    ("jw01324001001_03101_00001_nrs2_rate.fits", "JWST", "NIRSPEC", "NRS2"),
    ("jw01324001001_gs-acq1_2022_guider1_cal.fits", "JWST", "FGS", "FGS1"),
    ("r0104901001001002002_0003_wfi18_f158_cal.asdf", "ROMAN", "WFI", "WFI18"),
]


@pytest.mark.parametrize("name, telescope, instrument, detector", FILES)
def test_exposure_names(name, telescope, instrument, detector):
    assert _detect_telescope(name) == telescope
    assert BACKENDS[telescope].decode_filename(name) == (instrument, detector)
    assert default_fov_arcsec(detector) > 3


@pytest.mark.parametrize("path, filt", [("cosmos_f158_wcs.csv", "F158"), ("cosmos-f062_wcs.csv", "F062"), ("a_grism_wcs.csv", "GRISM"), ("a_prism_wcs.csv", "PRISM")])
def test_roman_filter_names(path, filt):
    assert BACKENDS["ROMAN"].filter_from_path(path) == filt


@pytest.mark.parametrize("pattern, name, keys, right", [
    ("STDPSF_WFI.._F158.*", FILES[6][0], ("WFI01_F158", "WFI18_F158"), "WFI18_F158"),
    ("STDPSF_NRS._F110W.*", FILES[4][0], ("NRS1_F110W", "NRS2_F110W"), "NRS2_F110W"),
    ("STDPSF_NRC.._F444W.*", FILES[0][0], ("NRCA5_F444W", "NRCB5_F444W"), "NRCA5_F444W"),
])
def test_an_exposure_gets_the_grid_of_its_detector(pattern, name, keys, right):
    grids = {f"STDPSF_{k}_MJD61337_FOV5_GRID9_OS4": np.zeros((4, 4, 1)) for k in keys}
    d = DrizzlePSF.__new__(DrizzlePSF)
    d.epsf_obj = SimpleNamespace(epsf=grids, epsf_meta={k: {"mjd": 61337.0} for k in grids})
    assert d._resolve_epsf_key(pattern, name, 61337.0).startswith(f"STDPSF_{right}")
    with pytest.raises(ValueError):
        d._resolve_epsf_key(pattern, "mosaic.fits", None)
    with pytest.raises(ValueError, match="asks for|decode"):
        d._resolve_epsf_key(pattern, FILES[2][0], None)


def test_region_map_knows_the_roman_detector():
    assert PSFRegionMap._parse_detector_from_key(FILES[6][0]) == "WFI18"


def _stpsf(cls):
    try:
        return getattr(stpsf, cls)()
    except Exception:  # noqa: BLE001
        pytest.skip("no stpsf reference data")


@pytest.mark.parametrize("telescope, instrument, detector, filt, cls", [
    ("JWST", "NIRISS", "NIS", "F150W", "NIRISS"), ("JWST", "NIRSPEC", "NRS2", "F110W", "NIRSpec"),
    ("JWST", "FGS", "FGS2", "FGS", "FGS"), ("ROMAN", "WFI", "WFI07", "F184", "WFI"), ("ROMAN", "WFI", "WFI07", "PRISM", "WFI")])
def test_a_grid_of_every_instrument(tmp_path, telescope, instrument, detector, filt, cls):
    scale = _stpsf(cls).pixelscale
    fac = PSFFactory(outdir=tmp_path, oversample=2, fov_arcsec=15 * scale)
    grid = fac.build(telescope=telescope, instrument=instrument, detector=detector, filter=filt, save=True)
    det = grid.meta["detector"]
    assert (det[0] if isinstance(det, tuple) else det) == detector
    assert np.isfinite(grid.data).all() and grid.data.max() > 0
    from psfquilt.psf import EffectivePSF
    e = EffectivePSF()
    e.load_jwst_stdpsf(local_dir=tmp_path, filter_pattern=f"STDPSF_{detector}_{filt}")
    assert len(e.epsf) == 1


def test_several_detectors_must_be_named():
    _stpsf("NIRSpec")
    for telescope, instrument, filt in (("JWST", "NIRSPEC", "F110W"), ("ROMAN", "WFI", "F158")):
        with pytest.raises(ValueError, match="name one of"):
            PSFFactory().build(telescope=telescope, instrument=instrument, filter=filt)


@pytest.mark.parametrize("version, step", [("2.2.0", -1), ("2.3.1", 1)])
def test_roman_grid_is_turned_only_for_stpsf_before_2_3_1(monkeypatch, version, step):
    wfi = _stpsf("WFI")
    monkeypatch.setattr(stpsf, "__version__", version)
    wfi.filter, wfi.detector = "F158", "WFI01"
    wfi.options["parity"] = "odd"
    plain = wfi.psf_grid(num_psfs=1, oversample=2, fov_pixels=11, all_detectors=False, verbose=False)
    grid = PSFFactory(oversample=2, fov_arcsec=11 * wfi.pixelscale).build(
        telescope="ROMAN", instrument="WFI", filter="F158", detector="WFI01", date=61337.0)
    np.testing.assert_allclose(grid.data, plain.data[:, ::step, ::step], rtol=1e-6)
    assert grid.meta["MJD-AVG"] == 61337.0
