"""PSF maps made from stamps at positions: sections, a smooth field, both; and fast drawing."""
import numpy as np
import pytest
from scipy.ndimage import map_coordinates, shift
from shapely.geometry import box

from psfquilt.psf_map import PSFRegionMap

Y, X = np.mgrid[-12:13, -12:13]


def gauss(s, dx=0.0, dy=0.0, e=0.0, turn=0.0):
    c, n = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    u, v = c * (X - dx) + n * (Y - dy), -n * (X - dx) + c * (Y - dy)
    p = np.exp(-(u**2 / (s * (1 + e)) ** 2 + v**2 / (s * (1 - e)) ** 2) / 2)
    return p / (2 * np.pi * s**2 * (1 - e**2))


@pytest.fixture
def stars():
    rng = np.random.default_rng(1)
    ra, dec = 150 + rng.uniform(0, 0.4, 200), 2 + rng.uniform(0, 0.4, 200)
    return ra, dec


CELLS = [box(150, 2, 150.2, 2.4), box(150.2, 2, 150.4, 2.4)]
base, east, north = gauss(2.0), 0.01 * (gauss(2.2) - gauss(2.0)), 0.02 * (gauss(1.9) - gauss(2.0))


def truth(ra, dec, jump=0.0):
    x, y = (ra - 150.2) * np.cos(np.radians(2.2)) * 60, (dec - 2.2) * 60
    return base + x * east + y * north + (jump if ra > 150.2 else 0.0) * (gauss(2.4) - base)


def worst(m, ra, dec, jump=0.0):
    return max(np.abs(m.get_psf(a, d) - truth(a, d, jump)).max() for a, d in zip(ra, dec)) / base.max()


def test_three_forms(stars):
    ra, dec = stars
    flat = np.array([truth(a, d) for a, d in zip(ra, dec)])
    both = np.array([truth(a, d, 1.0) for a, d in zip(ra, dec)])
    test = 150 + np.array([0.03, 0.17, 0.23, 0.37]), 2 + np.array([0.33, 0.04, 0.21, 0.36])
    smooth = PSFRegionMap.from_stamps(ra, dec, flat, degree=1)
    assert len(smooth.regions) == 1 and worst(smooth, *test) < 1e-5
    sections = PSFRegionMap.from_stamps(ra, dec, both, CELLS)
    assert sections.slopes is None and worst(sections, *test, 1.0) > 5e-3
    combined = PSFRegionMap.from_stamps(ra, dec, both, CELLS, degree=2)
    assert worst(combined, *test, 1.0) < 1e-5
    assert worst(PSFRegionMap.from_stamps(ra, dec, both, degree=2), *test, 1.0) > 5e-3  # smooth alone misses the jump


def test_sections_are_weighted_means(stars):
    ra, dec = stars
    st = np.array([gauss(s) for s in np.linspace(1.5, 2.5, len(ra))])
    w = np.linspace(1, 3, len(ra))
    m = PSFRegionMap.from_stamps(ra, dec, st, CELLS, weights=w)
    i = ra < 150.2
    np.testing.assert_allclose(m.psfs[0], np.average(st[i], axis=0, weights=w[i]), rtol=1e-4, atol=1e-8)
    assert m.regions.n_stamps.tolist() == [i.sum(), (~i).sum()]


def test_few_or_no_stamps(caplog):
    ra, dec = np.array([150.05, 150.1, 150.15]), np.array([2.1, 2.3, 2.2])
    st = np.array([gauss(s) for s in (1.9, 2.0, 2.1)])
    with caplog.at_level("INFO"):
        m = PSFRegionMap.from_stamps(ra, dec, st, CELLS, degree=2)
    assert "too few stamps" in caplog.text and "hold no stamp" in caplog.text
    np.testing.assert_allclose(m.get_psf(150.05, 2.1), st.mean(0), atol=1e-7)  # 3 stamps: constant
    np.testing.assert_allclose(m.get_psf(150.35, 2.1), st.mean(0), atol=1e-7)  # empty region: the neighbor's
    with pytest.raises(ValueError, match="no usable stamp"):
        PSFRegionMap.from_stamps(ra + 5, dec, st, CELLS)


def test_file_round_trip(tmp_path, stars):
    ra, dec = stars
    m = PSFRegionMap.from_stamps(ra, dec, np.array([truth(a, d, 1) for a, d in zip(ra, dec)]), CELLS, degree=1, pscale=0.055)
    m.to_file(tmp_path / "m.geojson")
    r = PSFRegionMap.from_geojson(tmp_path / "m.geojson")
    assert r.pscale == 0.055
    np.testing.assert_array_equal(r.get_psf(150.31, 2.07), m.get_psf(150.31, 2.07))


@pytest.mark.parametrize("degree", [0, 2])
def test_draw_is_get_psf_moved(stars, degree):
    ra, dec = stars
    m = PSFRegionMap.from_stamps(ra, dec, np.array([truth(a, d, 1) for a, d in zip(ra, dec)]), CELLS, degree=degree)
    rng = np.random.default_rng(2)
    a, d = 150 + rng.uniform(-0.02, 0.42, 40), 2 + rng.uniform(-0.02, 0.42, 40)
    dx, dy = rng.uniform(-1, 1, (2, 40))
    got = m.draw(a, d, dx, dy)
    for k in range(40):
        ref = shift(np.pad(m.get_psf(a[k], d[k]).astype(float), 9), (dy[k], dx[k]), order=3)[9:-9, 9:-9]
        np.testing.assert_allclose(got[k], ref, atol=2e-6 * base.max())
    np.testing.assert_allclose(m.draw(a, d), [m.get_psf(*q) for q in zip(a, d)], atol=1e-6 * base.max())
    assert (m.keys_at(a, d) == [m.lookup_key(*q) for q in zip(a, d)]).all()


def test_draw_turned_and_rescaled():
    m = PSFRegionMap.from_stamps([150.1], [2.2], [gauss(2.0, e=0.2)], pscale=0.05)
    np.testing.assert_allclose(m.draw(150.1, 2.2, rotation=30)[0], gauss(2.0, e=0.2, turn=30), atol=2e-3 * base.max())  # cubic splines
    big = m.draw(150.1, 2.2, dx=0.3, pscale=0.025, size=49)[0]
    assert big.sum() == pytest.approx(1, abs=1e-3)
    assert (big * np.arange(-24, 25)).sum() / big.sum() == pytest.approx(0.3, abs=2e-3)
    with pytest.raises(ValueError, match="parts of a pixel"):
        m.draw(150.1, 2.2, dx=1.5)


def test_sectioned_map_feeds_kernels(stars, caplog):
    ra, dec = stars
    m = PSFRegionMap.from_stamps(ra, dec, np.array([truth(a, d) for a, d in zip(ra, dec)]), degree=1)
    cells = [box(150 + i / 10, 2 + j / 10, 150.1 + i / 10, 2.1 + j / 10) for i in range(4) for j in range(4)]
    c = m.sectioned(cells)
    assert c.slopes is None and len(c.psfs) == 16
    np.testing.assert_allclose(c.get_psf(150.05, 2.05), m.get_psf(150.05, 2.05), atol=1e-7)
    assert len(c.matching_kernel_map(gauss(3.0), reg=1e-3).psfs) == 16
    with caplog.at_level("WARNING"):
        m.matching_kernel_map(gauss(3.0), reg=1e-3)
    assert "sectioned" in caplog.text
