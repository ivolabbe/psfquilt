"""Roman WFI backend for :mod:`psfquilt.psf_factory`: stpsf grids, one file per detector and filter."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import stpsf
from astropy.time import Time
from packaging.version import Version
from photutils.psf import GriddedPSFModel

from .jwst_psf import DEFAULT_FOV_PIXELS

_DETECTOR = re.compile(r"wfi(?:0[1-9]|1[0-8])(?!\d)", re.IGNORECASE)  # r0104901001001001001_0001_wfi01_f158_cal.asdf
_FILTER = re.compile(r"[-_](f\d{3}|grism[01]?|prism)(?=[-_.]|$)", re.IGNORECASE)


@dataclass(frozen=True)
class RomanBackend:
    """Roman WFI telescope backend for :class:`psfquilt.psf_factory.PSFFactory`."""

    name: str = "ROMAN"

    @staticmethod
    def detect(filename: str) -> bool:
        return _DETECTOR.search(filename) is not None

    @staticmethod
    def decode_filename(name: str) -> tuple[str, str]:
        m = _DETECTOR.search(name)
        if m is None:
            raise ValueError(f"Cannot decode Roman WFI detector from '{name}'")
        return "WFI", m.group(0).upper()

    @staticmethod
    def filter_from_path(path: str | os.PathLike) -> str:
        m = _FILTER.search(Path(path).name)
        if m is None:
            raise ValueError(f"Filter token not found in '{path}'")
        return m.group(1).upper()

    @staticmethod
    def detectors_for_filter(instrument: str, filt: str) -> list[str]:
        return [f"WFI{i:02d}" for i in range(1, 19)]

    @staticmethod
    def build(
        *,
        instrument: str,
        filter: str,
        detector: str | None = None,
        date: float | str | Time | None = None,
        num_psfs: int = 1,
        oversample: int = 4,
        fov_arcsec: float | None = None,
        use_detsampled_psf: bool = False,
        verbose: bool = False,
    ) -> GriddedPSFModel:
        """Build one grid; the arguments of :func:`psfquilt.jwst_psf.build_jwst_psf`.

        stpsf has one wavefront model for Roman, so ``date`` only labels the grid. The
        image of stpsf before 2.3.1 is turned by 180 degrees: only then does it fit stars
        in the science frame of L2 images (F158, 69 stars, stpsf 2.1.0: the misfit as
        delivered is 5 times larger). stpsf 2.3.1 corrected the order of inversion and
        rotation of the wavefront. Before 2.3.1 the grids also lack the charge diffusion of
        the detectors: the PSF is 9% narrower than stars in F158.
        """
        if instrument.upper() != "WFI":
            raise ValueError(f"Unsupported Roman instrument: {instrument!r}; known: ['WFI']")
        wfi = stpsf.WFI()
        if not detector:
            raise ValueError(f"WFI has 18 detectors: name one of {list(wfi.detector_list)}")
        wfi.filter = filter
        wfi.detector = detector
        wfi.options["parity"] = "odd"
        fov = {"fov_arcsec": fov_arcsec} if fov_arcsec is not None else {"fov_pixels": DEFAULT_FOV_PIXELS}
        grid = wfi.psf_grid(num_psfs=num_psfs, oversample=oversample, all_detectors=False,
                            use_detsampled_psf=use_detsampled_psf, verbose=verbose, **fov)
        if Version(stpsf.__version__) < Version("2.3.1"):
            grid.data[:] = grid.data[:, ::-1, ::-1].copy()
        if date is not None:
            when = date if isinstance(date, Time) else Time(date, format="mjd") if isinstance(date, (int, float)) else Time(date)
            grid.meta["DATE-OBS"], grid.meta["MJD-AVG"] = when.isot, float(when.mjd)
        return grid


roman_backend = RomanBackend()
