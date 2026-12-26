"""What makes psfquilt a package: no way back to mophongo, its data file, and the three lines that differ from mophongo."""

from __future__ import annotations

import ast
import re
import warnings
from importlib import resources
from pathlib import Path

import pytest

import psfquilt
from psfquilt import ee_anchor, psf, psf_map

SOURCES = sorted(Path(psfquilt.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_module_imports_mophongo(path):
    """mophongo depends on this package, never the other way round."""
    for node in ast.walk(ast.parse(path.read_text())):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        assert not [n for n in names if n.split(".")[0] == "mophongo"], f"{path.name}:{node.lineno}"


def test_reference_table_ships_with_the_package():
    """An install without data/ee_reference.ecsv fails here, not in the first run."""
    assert (resources.files("psfquilt") / "data" / ee_anchor.REFERENCE).is_file()
    assert len(ee_anchor.load_reference()) > 0


def test_geographic_crs_warning_filter_names_this_module():
    """The filter of psf_map.py works by module name, so it has to follow the module."""
    source = Path(psf_map.__file__).read_text()
    pattern = re.search(r'module=r"(.+)"', source).group(1)
    assert re.match(pattern, psf_map.__name__)
    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS.*distance", category=UserWarning,
                                module=pattern)
        warnings.warn_explicit("Geometry is in a geographic CRS. Results from 'distance' are likely incorrect.",
                               UserWarning, psf_map.__file__, 1, module=psf_map.__name__)
    assert not caught


def test_missing_wcs_table_is_written_by_regionmap(tmp_path, monkeypatch):
    """read_wcs_csv has regionmap write a missing _wcs.csv next to the mosaic."""
    import regionmap

    asked = []

    def write_table(mosaic, out_csv=None):
        asked.append((mosaic, out_csv))
        Path(out_csv).write_text(
            "file,ext,naxis,naxis1,naxis2,crpix1,crpix2,crval1,crval2,cd1_1,cd1_2,cd2_1,cd2_2,ctype1,ctype2,exptime\n"
            "a_cal.fits,1,2,100,100,50.5,50.5,150.0,2.0,-1.7e-5,0.0,0.0,1.7e-5,RA---TAN,DEC--TAN,100.0\n")

    monkeypatch.setattr(regionmap, "reconstruct_wcs", write_table)
    mosaic = str(tmp_path / "field-f770w_drz_sci.fits")
    keys, wcs, footprints, _ = psf.DrizzlePSF.read_wcs_csv(mosaic)
    assert asked == [(mosaic, str(tmp_path / "field-f770w_wcs.csv"))]
    assert keys == [("a_cal.fits", 1)] == list(wcs) == list(footprints)
