# psfquilt

The PSF of a mosaic at a sky position, and the kernels that match one band to
another. A mosaic is drizzled from many exposures, so its PSF changes with the
set of exposures. The package builds one PSF stamp per region of constant
exposure set, by drizzling PSF grids the way the exposures were drizzled.

| Module | Holds |
|---|---|
| `psf` | `PSF` (a stamp: analytic or from an array, matching kernels, diagnostics), `DrizzlePSF` (drizzled stamps from a `_wcs.csv` table and STDPSF grids), encircled energies |
| `psf_map` | `PSFRegionMap`: regions on the sky with one stamp or kernel each; overlay, lookup, files, convolution by region |
| `psf_factory`, `jwst_psf` | `PSFFactory`: makes PSF grids per detector and date with stpsf |
| `ee_anchor` | the encircled-energy curves of the JWST calibration (`data/ee_reference.ecsv`) and the factor that ties stamps to them |
| `utils` | profiles, convolution, matching kernels, WCS helpers |

The package knows instruments, exposure tables, PSF grids, stamps and kernels.
It does not know a photometry run, and it never imports mophongo.

## Where it comes from

Cut from [mophongo](https://github.com/ivolabbe/mophongo) at commit `5cca27ecd07dcaee4ce169577567364c07434521`.
The first commit holds the five modules and the table byte for byte, and in
`utils.py` 18 functions of `mophongo/utils.py` with their source text
unchanged. For `git blame` before that commit, look in mophongo at `5cca27e`: in
the first commit a line of the five modules has the same number there. The
second commit changes three code lines and the names in the docstrings.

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

MIT
