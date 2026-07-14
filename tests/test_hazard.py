import numpy as np
from scipy.stats import norm

from psha.gmpe import ParametricGMPE
from psha.geometry import Site
from psha.hazard import (
    classical_hazard_curve,
    exceedance_probability,
    return_period_iml,
)
from psha.mfd import EvenlyDiscretizedMFD, TruncatedGRMFD
from psha.montecarlo import stochastic_hazard_curve
from psha.sources import AreaSource, PointSource


def test_exceedance_probability_untruncated_matches_normal():
    iml = np.array([np.exp(0.0)])  # ln(iml) = 0
    mean_ln = np.array([0.0])
    sigma = np.array([1.0])
    poe = exceedance_probability(iml, mean_ln, sigma, truncation=None)
    assert abs(float(poe[0, 0]) - 0.5) < 1e-12  # median -> 0.5


def test_exceedance_probability_truncation_bounds():
    iml = np.array([np.exp(5.0)])  # far above the mean
    poe = exceedance_probability(iml, np.array([0.0]), np.array([1.0]), truncation=3.0)
    assert float(poe[0, 0]) == 0.0  # beyond +3 sigma -> never exceeded
    iml_low = np.array([np.exp(-5.0)])
    poe_low = exceedance_probability(iml_low, np.array([0.0]), np.array([1.0]), 3.0)
    assert float(poe_low[0, 0]) == 1.0  # below -3 sigma -> always exceeded


def test_classical_single_rupture_analytic():
    """One rupture, one magnitude: hazard must equal nu * P(Y>y) exactly."""
    rate = 0.02
    mfd = EvenlyDiscretizedMFD(min_mag=6.0, bin_width=0.1, occurrence_rates=(rate,))
    # Put the source due north of the site so the distance is controllable.
    site = Site(lon=0.0, lat=0.0, name="s")
    src = PointSource(lon=0.0, lat=1.0, mfd=mfd, depth_km=0.0, name="p")
    gmpe = ParametricGMPE()  # uses Rrup; depth 0 -> Rrup == Repi

    from psha.geometry import haversine_km
    r = float(haversine_km(0.0, 0.0, 0.0, 1.0))
    mean_ln, sigma_ln = gmpe.get_mean_stddev(np.array([6.0]), np.array([r]), 760.0)

    imls = np.array([0.05, 0.1, 0.2])
    trunc = 3.0
    denom = norm.cdf(trunc) - norm.cdf(-trunc)
    eps = (np.log(imls) - mean_ln[0]) / sigma_ln[0]
    expected_poe = (norm.cdf(trunc) - norm.cdf(np.clip(eps, -trunc, trunc))) / denom
    expected = rate * expected_poe

    curve = classical_hazard_curve(site, [src], gmpe, imls, truncation=trunc)
    assert np.allclose(curve.rates, expected, rtol=1e-9, atol=1e-15)


def test_return_period_interpolation_roundtrip():
    imls = np.logspace(-2, 0, 50)
    # Construct a curve with a known power-law rate so we can invert exactly.
    # rate(iml) = 0.1 * iml**-2 spans [0.1, 1000] over iml in [0.01, 1].
    rates = 0.1 * imls ** (-2.0)
    tr = 3.0  # target rate 1/3 lies inside the sampled rate range
    iml = return_period_iml(imls, rates, tr)
    rate_check = 0.1 * iml ** (-2.0)
    assert abs(rate_check - 1.0 / tr) / (1.0 / tr) < 1e-6

    # Out-of-range return periods return NaN rather than extrapolating.
    assert np.isnan(return_period_iml(imls, rates, 475.0))


def test_classical_matches_montecarlo():
    """Monte-Carlo hazard should converge to the classical result."""
    mfd = TruncatedGRMFD.from_rate(4.5, 7.0, b_val=1.0, rate_above_min=0.5)
    area = AreaSource(
        [-0.5, 0.5, 0.5, -0.5], [-0.5, -0.5, 0.5, 0.5],
        mfd, depth_km=8.0, spacing_km=15.0,
    )
    site = Site(0.0, 0.0, name="c")
    gmpe = ParametricGMPE()
    imls = np.logspace(np.log10(0.01), np.log10(0.6), 15)

    classical = classical_hazard_curve(site, [area], gmpe, imls, truncation=3.0)
    rng = np.random.default_rng(123)
    mc = stochastic_hazard_curve(
        site, [area], gmpe, imls, duration_years=500_000.0,
        truncation=3.0, rng=rng,
    )

    # Compare where the classical rate is well-sampled (not in the deep tail).
    mask = classical.rates > 1e-4
    ratio = mc.rates[mask] / classical.rates[mask]
    assert np.all(np.abs(ratio - 1.0) < 0.15)


def test_area_source_rate_conserved():
    """Splitting an area source across nodes must preserve the total rate."""
    mfd = TruncatedGRMFD.from_rate(4.5, 7.0, b_val=1.0, rate_above_min=0.5)
    area = AreaSource(
        [0, 1, 1, 0], [0, 0, 1, 1], mfd, spacing_km=20.0,
    )
    total = sum(r.annual_rate for r in area.iter_ruptures())
    assert abs(total - mfd.total_rate) < 1e-9
