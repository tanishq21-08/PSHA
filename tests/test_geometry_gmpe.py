import numpy as np

from psha.geometry import Site, discretize_polygon, haversine_km
from psha.gmpe import BooreAtkinson2008PGA, ParametricGMPE


def test_haversine_known_distance():
    # ~1 degree of latitude is ~111.19 km.
    d = haversine_km(0.0, 0.0, 0.0, 1.0)
    assert abs(float(d) - 111.19) < 0.5


def test_discretize_polygon_counts_and_containment():
    lons = [0.0, 1.0, 1.0, 0.0]
    lats = [0.0, 0.0, 1.0, 1.0]
    px, py = discretize_polygon(np.array(lons), np.array(lats), spacing_km=20.0)
    assert px.size > 5
    assert np.all((px >= -1e-6) & (px <= 1.0 + 1e-6))
    assert np.all((py >= -1e-6) & (py <= 1.0 + 1e-6))


def test_parametric_gmpe_monotonic():
    g = ParametricGMPE()
    m, _ = g.get_mean_stddev(np.array([6.0]), np.array([10.0, 50.0, 100.0]), 760.0)
    # PGA decreases with distance.
    assert m[0] > m[1] > m[2]
    m2, _ = g.get_mean_stddev(np.array([5.0, 6.0, 7.0]), np.array([20.0]), 760.0)
    # PGA increases with magnitude.
    assert m2[0] < m2[1] < m2[2]


def test_parametric_gmpe_plausible_pga():
    g = ParametricGMPE()
    m, s = g.get_mean_stddev(np.array([6.5]), np.array([10.0]), 760.0)
    pga = float(np.exp(m[0]))
    # A M6.5 at 10 km on rock should give a few tenths of g.
    assert 0.05 < pga < 1.0
    assert abs(float(s[0]) - 0.60) < 1e-9


def test_ba08_monotonic_and_site_effect():
    g = BooreAtkinson2008PGA(mechanism="strike_slip")
    m, _ = g.get_mean_stddev(np.array([6.0]), np.array([5.0, 30.0, 100.0]), 760.0)
    assert m[0] > m[1] > m[2]

    # Softer site (lower Vs30) should amplify weak motion relative to rock.
    soft, _ = g.get_mean_stddev(np.array([5.0]), np.array([50.0]), 300.0)
    rock, _ = g.get_mean_stddev(np.array([5.0]), np.array([50.0]), 760.0)
    assert float(soft[0]) > float(rock[0])


def test_ba08_reference_site_zero_site_term():
    # At Vs30 = Vref = 760, the site term must vanish (F_S = 0).
    g = BooreAtkinson2008PGA()
    fm = g._magnitude_term(np.array([6.0]))
    fd = g._distance_term(np.array([6.0]), np.array([20.0]))
    fs = g._site_term(np.array([760.0]), np.exp(fm + fd))
    assert abs(float(fs[0])) < 1e-9
