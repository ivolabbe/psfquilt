# psfquilt

The PSF of a mosaic at a sky position, and the kernels that match one band to
another. A mosaic is drizzled from many exposures, so its PSF changes with the
set of exposures. The package finds the regions of constant exposure set and
drizzles PSF grids at a position in each, the way the exposures were drizzled:
one stamp per region.

PSF grids can be made for JWST only (NIRCam, MIRI), and the encircled-energy
reference is for JWST. Drizzling and region maps also take grids and stamps of
other telescopes; that is not tested.

| Module | Holds |
|---|---|
| `psf` | `PSF` (a stamp: analytic or from an array, matching kernels, diagnostics), `DrizzlePSF` (drizzled stamps from a `_wcs.csv` table and STDPSF grids), encircled energies |
| `psf_map` | `PSFRegionMap`: regions on the sky with one stamp or kernel each; overlay, lookup, files, convolution by region |
| `psf_factory`, `jwst_psf` | `PSFFactory`: makes PSF grids per detector and date with stpsf, for JWST |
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

### From stamps you already have

A map needs no exposure table: stars or model PSFs at positions are enough.

```python
sections = PSFRegionMap.from_stamps(ra, dec, stamps, regions=polygons)            # one PSF per region
smooth = PSFRegionMap.from_stamps(ra, dec, stamps, degree=2)                      # one field, polynomial in x and y
both = PSFRegionMap.from_stamps(ra, dec, stamps, regions=polygons, degree=1)      # jumps between regions, smooth inside

psf_images = both.draw(ra_sources, dec_sources, dx, dy)   # one stamp per source, moved by dx, dy pixels
cells = smooth.sectioned(small_polygons)                  # constant PSFs again, for matching_kernel_map and convolve_image
```

`draw` makes 28,000 to 48,000 stamps of 51 x 51 pixels per second on one core.
A polynomial runs away outside the stamps that made it: do not use it beyond them.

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
