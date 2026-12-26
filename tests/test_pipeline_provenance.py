"""Cache provenance, PSF-grid autobuild settings, and the run log."""
from __future__ import annotations


import numpy as np
import pytest
from shapely.geometry import box

from psfquilt.psf_map import PSFRegionMap


def _region_map(n_psf: int = 2) -> PSFRegionMap:
    prm = PSFRegionMap.from_footprints(
        {"a": box(0, 0, 1, 1), "b": box(0.5, 0.5, 1.5, 1.5)}
    )
    prm.psfs = np.ones((len(prm.regions), 8, 8)) / 64.0
    return prm


def test_fov_agnostic_pattern_reads_old_and_new_names():
    """A pattern without _FOV finds files with one, and vice versa.

    Every config generated so far has an FOV-less pattern, and every grid
    already on disk has an FOV-less name. Both have to keep working while the
    new names appear alongside them.
    """
    import re

    from psfquilt.jwst_psf import default_fov_arcsec, fov_agnostic_pattern

    pattern = r"UDS_NRC.._F444W_MJD\d+_GRID25_OS4"
    rx = re.compile(fov_agnostic_pattern(pattern))
    assert rx.search("UDS_NRCA5_F444W_MJD59790_GRID25_OS4")        # old name
    assert rx.search("UDS_NRCA5_F444W_MJD59790_FOV4_GRID25_OS4")   # new name

    # a pattern that names an FOV is specific on purpose and is left alone --
    # the halo grids rely on that
    halo = r"UDS_NRC.._F444W_MJD\d+_FOV30_GRID1_OS4"
    assert fov_agnostic_pattern(halo) == halo
    assert not re.compile(halo).search("UDS_NRCA5_F444W_MJD59790_FOV4_GRID1_OS4")

    # the default is DEFAULT_FOV_PIXELS native pixels, so it is per detector:
    # NIRCam long-wave 63 mas, short-wave 31, MIRI 111
    from psfquilt.jwst_psf import DEFAULT_FOV_PIXELS

    assert default_fov_arcsec("NRCA5") == pytest.approx(DEFAULT_FOV_PIXELS * 0.0629, rel=1e-3)
    assert default_fov_arcsec("NRCB1") == pytest.approx(DEFAULT_FOV_PIXELS * 0.031, rel=2e-2)
    assert default_fov_arcsec("MIRI") == pytest.approx(DEFAULT_FOV_PIXELS * 0.1109, rel=1e-3)
    assert default_fov_arcsec("SOMETHING_ELSE") is None


def test_epsf_key_resolves_across_the_fov_token():
    """A FOV-less pattern must resolve to the FOV-named key that was loaded.

    The loader relaxes the pattern to find the files, so the keys it stores are
    filenames carrying ``_FOV``. Resolving the per-frame key with the raw
    pattern then matched nothing and returned the pattern itself, and every
    position failed with a KeyError listing the keys that plainly did match --
    which is how the first CANFAR run2 campaign died, nine minutes into each
    prep job.
    """
    from types import SimpleNamespace

    from psfquilt.psf import DrizzlePSF

    keys = ["COSMOS_NRCA5_F444W_MJD59934_FOV4_GRID25_OS4",
            "COSMOS_NRCA5_F444W_MJD60043_FOV6_GRID25_OS4"]
    dpsf = DrizzlePSF.__new__(DrizzlePSF)
    dpsf.epsf_obj = SimpleNamespace(
        epsf={k: None for k in keys},
        epsf_meta={"COSMOS_NRCA5_F444W_MJD59934_FOV4_GRID25_OS4": {"mjd": 59934.0},
                   "COSMOS_NRCA5_F444W_MJD60043_FOV6_GRID25_OS4": {"mjd": 60043.0}},
    )
    pattern = r"COSMOS_NRC.._F444W_MJD\d+_GRID25_OS4"

    # nearest MJD wins, across both field-of-view generations
    assert dpsf._resolve_epsf_key(pattern, "jw01_nrcalong_cal.fits", 59940.0) == keys[0]
    assert dpsf._resolve_epsf_key(pattern, "jw01_nrcalong_cal.fits", 60050.0) == keys[1]


def test_pixel_scale_round_trips_through_geojson(tmp_path):
    """A reloaded map must still know the grid its stamps were drizzled onto.

    Without it the map falls back on the 1.0 "radii in pixels" default, and
    every radius read off the growth curve as arcsec is wrong by 1/pscale.
    """
    prm = _region_map()
    prm.pscale = 0.08
    path = tmp_path / "psf.geojson"
    prm.to_file(str(path))

    assert PSFRegionMap.from_geojson(str(path)).pscale == 0.08
    # an explicit kwarg still wins, as the docstring promises
    assert PSFRegionMap.from_geojson(str(path), pscale=0.04).pscale == 0.04


def test_overlay_keeps_the_pixel_scale():
    """The kernel map is an overlay; it lives on the same stamps as its parent."""
    prm = _region_map()
    prm.pscale = 0.04
    assert prm.overlay_with(_region_map()).pscale == 0.04


def test_psf_factory_parallel_defaults_and_job_uniqueness(tmp_path, monkeypatch):
    """One job per (detector, date), each writing its own filename.

    That uniqueness is what makes the build parallelisable at all: the jobs
    share nothing and never target the same file. Parallelism across
    *patterns* is a different matter -- every band of a field derives the same
    ``pattern_hi``, so two bands building at once do collide, which is why a
    campaign builds one band of a field first.
    """
    import types

    from psfquilt import psf_factory as pf

    assert pf.PSFFactory().workers == 1, "serial by default; callers opt in"

    csv = tmp_path / "uds_f444w_wcs.csv"
    csv.write_text(
        "file,mjd-avg\njw01_nrca5.fits,60000.2\njw02_nrca5.fits,60005.7\n"
    )

    built = []

    def fake_build(**kw):
        built.append((kw["detector"], kw["date"]))
        return types.SimpleNamespace(
            data=np.zeros((1, 4, 4), dtype=np.float32),
            grid_xypos=np.array([[10, 10]]),
            meta={"detector": kw["detector"], "filter": kw["filter"]},
        )

    # JWSTBackend is a frozen dataclass whose build() calls this module
    # function, so patch there rather than on the instance
    from psfquilt import jwst_psf as jp
    monkeypatch.setattr(jp, "build_jwst_psf", fake_build)

    out = tmp_path / "PSF"
    fac = pf.PSFFactory(prefix="UDS", outdir=str(out), num_psfs=1, oversample=4)
    fac.from_csv(csv, date_mode="all", save=True)

    # F444W is NIRCam LW, so both long-wave detectors are built: the job
    # count is detectors x unique integer MJDs, each in its own file
    assert sorted(built) == [("NRCA5", 60000.0), ("NRCA5", 60006.0),
                             ("NRCB5", 60000.0), ("NRCB5", 60006.0)]
    assert len(set(built)) == len(built)
    assert len(sorted(out.glob("*.fits"))) == 4

    # and a second run skips what already exists rather than rebuilding it
    built.clear()
    fac.from_csv(csv, date_mode="all", save=True)
    assert built == []
