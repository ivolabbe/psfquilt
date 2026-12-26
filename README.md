# psfquilt

The PSF of a mosaic at a sky position, and the kernels that match one band to
another. A mosaic is drizzled from many exposures, so its PSF changes with the
set of exposures. The package finds the regions of constant exposure set and
drizzles PSF grids at a position in each, the way the exposures were drizzled:
one stamp per region.

PSF grids can be made for every imager that stpsf models:

| Telescope | Instruments | Checked against real stars |
|---|---|---|
| JWST | NIRCam, MIRI, NIRISS, NIRSpec, FGS | NIRCam and MIRI only |
| Roman | WFI, 18 detectors, F062 to F213, grisms and prism | orientation (F158, 69 stars); 9% too narrow, see below |

- Roman: stpsf before 2.3.1 has no charge diffusion in its WFI grids, so the PSF is 9% narrower than
  stars in F158 (an extra Gaussian of 35 mas sigma makes up for it). The PSF
  measured in flight (CRDS, `epsf`) fits stars better; `write_stdpsf` writes such
  an array as a grid.
- Grism and prism: the grid is the image of a point source without dispersion.
- Not covered: IFUs, the Roman coronagraph (dropped by stpsf 2.3), and HST, which stpsf does not model.
- The encircled-energy reference is for NIRCam and MIRI.

| Module | Holds |
|---|---|
| `psf` | `PSF` (a stamp: analytic or from an array, matching kernels, diagnostics), `DrizzlePSF` (drizzled stamps from a `_wcs.csv` table and STDPSF grids), encircled energies |
| `psf_map` | `PSFRegionMap`: regions on the sky with one stamp or kernel each; overlay, lookup, files, convolution by region |
| `psf_factory`, `jwst_psf`, `roman_psf` | `PSFFactory`: makes PSF grids per detector and date with stpsf |
| `ee_anchor` | the encircled-energy curves of the JWST calibration (`data/ee_reference.ecsv`) and the factor that ties stamps to them |
| `utils` | profiles, convolution, matching kernels, WCS helpers |

The package knows instruments, exposure tables, PSF grids, stamps and kernels.
It does not know a photometry run, and it never imports mophongo.

## Use

```python
from psfquilt.psf import DrizzlePSF
from psfquilt.psf_map import PSFRegionMap

# field-f770w_wcs.csv, one row per exposure, lies next to the mosaic; PSF/ holds the STDPSF grids.
# The mosaic's header needs KERNEL and PIXFRAC, or give kernel= and pixfrac= here.
dpsf = DrizzlePSF(driz_image="field-f770w_drz_sci.fits")
dpsf.load_jwst_stdpsf(local_dir="PSF", filter_pattern=r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4")

psfs = PSFRegionMap.from_footprints(dpsf.footprint, name="f770w").overlay_with(dpsf.driz_footprint)
psfs.pscale = dpsf.driz_pscale
points = psfs.regions.set_index("psf_key").sort_index().representative_point()
psfs.psfs = dpsf.get_psf_radec([(p.x, p.y) for p in points], size=4.0, center=True)  # 4 arcsec stamps
psfs.to_file("psf_f770w.geojson")  # the regions; the stamps go to psf_f770w.fits

stamp = psfs.get_psf(34.5, -5.2)  # the PSF at a position (degrees)
kernels = psfs.matching_kernel_map(psfs.gaussian_psf_map(9.0), reg=1e-3)  # to a Gaussian, FWHM in mosaic pixels
```

## Where it comes from

Cut from [mophongo](https://github.com/ivolabbe/mophongo) at commit `5cca27ecd07dcaee4ce169577567364c07434521`.
The first commit holds the five modules and the table byte for byte, and in
`utils.py` 18 functions of `mophongo/utils.py` with their source text
unchanged. For `git blame` before that commit, look in mophongo at `5cca27e`: in
the first commit a line of the five modules has the same number there. The
second commit changes three code lines and the names in the docstrings, the third
texts and messages. Version 0.1.0 computes the same as mophongo there.

## How mophongo uses it

mophongo requires one exact version, by git tag, and stops at import when
another one is installed. The commit of mophongo in a run log therefore still
identifies the PSF code. `mophongo.psf`, `mophongo.psf_map`,
`mophongo.psf_factory`, `mophongo.jwst_psf` and `mophongo.ee_anchor` are the
modules of this package under their old names, and `mophongo.utils` imports the
moved functions back.

What a run decides stays in mophongo: the `psf` block of the run config, the
broadening defaults, the file names, and the fields that tell whether a stored
PSF map is still valid.

A change here reaches a run in two steps: a new version and tag here, then a
mophongo commit that moves the pin (`pyproject.toml` and `mophongo/__init__.py`).

## Install

```bash
pip install git+https://github.com/ivolabbe/psfquilt.git
```

Python 3.11 or 3.12. `stpsf` needs its reference data (`STPSF_PATH`) to make new
grids; reading existing grids does not.

## Test

```bash
python -m pytest
```

## License

MIT. Parts are adapted from [grizli](https://github.com/gbrammer/grizli) (MIT,
Gabe Brammer); see `LICENSE`.
