"""The example of the README runs, on a made-up field: a mosaic of three exposures and one F770W grid of 3 x 3 Gaussians."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from psfquilt.psf import psf_core_fwhm
from psfquilt.utils import fftconvolve


def _write_field(where: Path) -> None:
    n, s, d = 1500, 0.08 / 3600, 0.11 / 3600
    tan = dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=34.5, CRVAL2=-5.2)
    head = fits.Header(dict(tan, CRPIX1=n / 2 + 0.5, CRPIX2=n / 2 + 0.5, CD1_1=-s, CD1_2=0.0, CD2_1=0.0, CD2_2=s,
                            KERNEL="square", PIXFRAC=0.8))
    fits.writeto(where / "field-f770w_drz_sci.fits", np.zeros((n, n), "f4"), head)
    rows = [{"file": f"jw0{i}_mirimage_cal.fits", "ext": 1, "exptime": 100.0, "naxis": 2, "naxis1": 1032, "naxis2": 1024,
             "crpix1": 700.0 + dx, "crpix2": 500.0 + dy, "cd1_1": -d, "cd1_2": 0.0, "cd2_1": 0.0, "cd2_2": d,
             "mjd-avg": 60000.0 + i, **{k.lower(): v for k, v in tan.items()}}
            for i, (dx, dy) in enumerate([(0, 0), (200, 100), (-150, 250)])]
    Table(rows).write(where / "field-f770w_wcs.csv")
    m = 81 * 4 + 1  # 81 native pixels at oversampling 4
    y, x = np.indices((m, m)) - m // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / (4 * 1.05) ** 2)
    psf *= 16 / psf.sum()
    head = fits.Header(dict(NXPSFS=3, NYPSFS=3, IPSFX01=0, IPSFX02=516, IPSFX03=1032, JPSFY01=0, JPSFY02=512, JPSFY03=1024,
                            OVERSAMP=4, INSTRUME="MIRI", DETECTOR="MIRIM", FILTER="F770W", FOV=81 * 0.11))
    head["MJD-AVG"] = 60000.0
    (where / "PSF").mkdir()
    fits.writeto(where / "PSF" / "STDPSF_MIRI_F770W_MJD60000_FOV9_GRID9_OS4.fits", np.stack([psf] * 9).astype("f4"), head)


def test_the_example_of_the_readme_runs(tmp_path, monkeypatch):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code = re.search(r"## Use\n\n```python\n(.*?)```", readme, flags=re.S)[1]
    _write_field(tmp_path)
    monkeypatch.chdir(tmp_path)
    names: dict = {}
    exec(compile(code, "README.md", "exec"), names)

    psfs, kernels = names["psfs"], names["kernels"]
    assert len(psfs.regions) == len(psfs.psfs) >= 3
    np.testing.assert_allclose(psfs.psfs.sum(axis=(1, 2)), 1.0, atol=0.02)  # +-1% from stamp to stamp in this field
    np.testing.assert_allclose(kernels.psfs.sum(axis=(1, 2)), 1.0, atol=0.01)
    assert (tmp_path / "psf_f770w.fits").exists() and names["stamp"].shape == psfs.psfs[0].shape
    matched = fftconvolve(psfs.psfs[0], kernels.psfs[0], mode="same")
    np.testing.assert_allclose(psf_core_fwhm(matched), 9.0, rtol=0.03)
