import numpy as np

from psha.mfd import TruncatedGRMFD
from psha.recurrence import aki_utsu_b_value, fit_recurrence, maximum_curvature_mc


def _synthetic_mags(b, mmin, mmax, n, seed=0):
    rng = np.random.default_rng(seed)
    beta = b * np.log(10.0)
    u = rng.uniform(size=n)
    denom = 1.0 - np.exp(-beta * (mmax - mmin))
    return mmin - np.log(1.0 - u * denom) / beta


def test_aki_utsu_recovers_b():
    mags = _synthetic_mags(b=1.0, mmin=3.0, mmax=8.0, n=200_000)
    b, berr = aki_utsu_b_value(mags, mc=3.0, bin_width=0.0)  # continuous mags
    assert abs(b - 1.0) < 0.02
    assert berr > 0


def test_maximum_curvature_mc_near_min():
    mags = _synthetic_mags(b=1.0, mmin=3.0, mmax=8.0, n=50_000)
    mc = maximum_curvature_mc(mags, bin_width=0.1)
    # Exponential FMD peaks at the smallest complete bin.
    assert 2.9 <= mc <= 3.2


def test_fit_recurrence_rate_and_a():
    mags = _synthetic_mags(b=1.0, mmin=3.0, mmax=8.0, n=10_000)
    fit = fit_recurrence(mags, duration_years=100.0, mc=3.0, bin_width=0.0)
    assert abs(fit.rate_above_mc - 100.0) < 1.0  # 10000 events / 100 yr
    # a = log10(rate) + b*mc
    assert abs(fit.a_val - (np.log10(fit.rate_above_mc) + fit.b_val * 3.0)) < 1e-9


def test_mfd_total_rate_consistency():
    mfd = TruncatedGRMFD.from_rate(4.0, 7.5, b_val=1.0, rate_above_min=1.0)
    rates = mfd.get_rates()
    total = sum(r for _, r in rates)
    assert abs(total - mfd.total_rate) < 1e-6
    # total rate above 4.0 is slightly below 1.0 because of the 7.5 truncation
    assert total < 1.0 and total > 0.999 * (1 - 10 ** (-1.0 * 3.5))


def test_mfd_pdf_integrates_to_one():
    mfd = TruncatedGRMFD.from_rate(4.0, 8.0, b_val=0.9, rate_above_min=2.0)
    m = np.linspace(4.0, 8.0, 100_001)
    integral = np.trapezoid(mfd.magnitude_pdf(m), m)
    assert abs(integral - 1.0) < 1e-3
