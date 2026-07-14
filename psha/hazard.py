"""Classical (Cornell-McGuire) PSHA engine and hazard-curve utilities.

The mean annual rate at which a site exceeds a ground-motion level ``y`` is

    lambda(Y > y) = sum_ruptures  nu_k * P(Y > y | m_k, r_k)

where ``nu_k`` is the annual rate of rupture ``k`` and ``P(Y > y | m, r)`` comes
from the GMPE's log-normal distribution (optionally truncated at ``+/- eps``
standard deviations).  Discretising every source into ruptures turns Cornell's
double integral over magnitude and distance into this single sum -- exact given
the discretisation, and trivially vectorised over IM levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import norm

from .geometry import Site, epicentral_distance
from .gmpe import GMPE, DistanceType
from .sources import Rupture, Source, collect_ruptures


def site_distances(
    site: Site, lons: np.ndarray, lats: np.ndarray, depths: np.ndarray,
    distance_type: DistanceType,
) -> np.ndarray:
    """Distance from ``site`` to each rupture under the required metric.

    For point-decomposed sources ``Rjb == Repi`` and ``Rrup == Rhypo``.
    """
    repi = epicentral_distance(site, lons, lats)
    if distance_type in (DistanceType.REPI, DistanceType.RJB):
        return repi
    # slant distance to the hypocentre
    return np.sqrt(repi**2 + np.asarray(depths, float) ** 2)


def exceedance_probability(
    iml: np.ndarray,
    mean_ln: np.ndarray,
    sigma_ln: np.ndarray,
    truncation: Optional[float] = 3.0,
) -> np.ndarray:
    """P(Y > iml) for a log-normal Y, optionally truncated at ``+/- truncation``.

    ``iml`` has shape ``(L,)`` (IM levels); ``mean_ln``/``sigma_ln`` have shape
    ``(K,)`` (ruptures).  Returns shape ``(L, K)``.

    With no truncation this is the standard normal survival function of the
    epsilon value ``(ln iml - mean_ln)/sigma``.  With truncation the log-normal
    is renormalised over ``[-truncation, +truncation]`` sigmas, matching the
    convention used by OpenQuake.
    """
    ln_iml = np.log(np.asarray(iml, float))[:, None]  # (L, 1)
    mu = np.asarray(mean_ln, float)[None, :]  # (1, K)
    sig = np.asarray(sigma_ln, float)[None, :]  # (1, K)
    eps = (ln_iml - mu) / sig  # (L, K)

    if truncation is None or truncation == 0:
        if truncation == 0:
            # Deterministic (median) ground motion: step at the median.
            return (eps < 0).astype(float)
        return norm.sf(eps)

    # Truncated normal survival, renormalised over [-t, t].
    t = float(truncation)
    denom = norm.cdf(t) - norm.cdf(-t)
    eps_clipped = np.clip(eps, -t, t)
    poe = (norm.cdf(t) - norm.cdf(eps_clipped)) / denom
    # Below the lower truncation the level is always exceeded; above the upper,
    # never.  clip already handled interior; enforce the tails explicitly.
    poe = np.where(eps <= -t, 1.0, poe)
    poe = np.where(eps >= t, 0.0, poe)
    return poe


@dataclass
class HazardCurve:
    """A site hazard curve: annual exceedance rate vs intensity level.

    Attributes
    ----------
    imls:
        Intensity measure levels (e.g. PGA in g), increasing.
    rates:
        Mean annual rate of exceedance for each level.
    imt, site_name:
        Metadata.
    investigation_time:
        Reference period (years) for converting rates to probabilities.
    """

    imls: np.ndarray
    rates: np.ndarray
    imt: str = "PGA"
    site_name: str = ""
    investigation_time: float = 1.0

    def probabilities(self, investigation_time: Optional[float] = None) -> np.ndarray:
        """Poisson probability of exceedance in ``investigation_time`` years."""
        t = self.investigation_time if investigation_time is None else investigation_time
        return 1.0 - np.exp(-self.rates * t)

    def iml_at_return_period(self, return_period_years: float) -> float:
        """Intensity level exceeded on average once per ``return_period_years``."""
        return return_period_iml(self.imls, self.rates, return_period_years)

    def iml_at_poe(self, poe: float, investigation_time: float) -> float:
        """Intensity level with probability ``poe`` of exceedance in a period.

        E.g. ``poe=0.10, investigation_time=50`` is the classic 475-year design
        motion (10% in 50 years).
        """
        target_rate = -np.log(1.0 - poe) / investigation_time
        return return_period_iml(self.imls, self.rates, 1.0 / target_rate)


def return_period_iml(
    imls: np.ndarray, rates: np.ndarray, return_period_years: float
) -> float:
    """Interpolate the IML for a target return period (= 1/rate).

    Interpolation is linear in ``log(rate)`` vs ``log(iml)`` -- the space in
    which hazard curves are closest to straight -- which is the standard way to
    read a design ground motion off a hazard curve.
    """
    imls = np.asarray(imls, float)
    rates = np.asarray(rates, float)
    target = 1.0 / return_period_years

    # Keep strictly positive, decreasing-rate portion for a clean interpolation.
    valid = rates > 0
    x = imls[valid]
    y = rates[valid]
    if x.size < 2:
        return float("nan")
    if target > y[0]:
        return float("nan")  # below the smallest IML sampled
    if target < y[-1]:
        return float("nan")  # beyond the largest IML sampled
    ln_iml = np.log(x)
    ln_rate = np.log(y)
    # ln_rate is decreasing; np.interp needs increasing x, so reverse.
    return float(np.exp(np.interp(np.log(target), ln_rate[::-1], ln_iml[::-1])))


def classical_hazard_curve(
    site: Site,
    sources: Sequence[Source],
    gmpe: GMPE,
    imls: np.ndarray,
    truncation: Optional[float] = 3.0,
    max_distance_km: Optional[float] = None,
) -> HazardCurve:
    """Compute a hazard curve at ``site`` by Cornell-McGuire integration.

    Parameters
    ----------
    site:
        Evaluation site.
    sources:
        Seismic sources; each is decomposed into ruptures.
    gmpe:
        Ground-motion model.
    imls:
        Intensity levels at which to evaluate the annual exceedance rate.
    truncation:
        Epsilon truncation for the GMPE log-normal (``None`` = untruncated).
    max_distance_km:
        Optional integration cutoff; ruptures beyond this contribute nothing.
    """
    imls = np.asarray(imls, float)
    ruptures = collect_ruptures(sources)
    mags, rates, lons, lats, depths = _rupture_arrays(ruptures)
    if mags.size == 0:
        return HazardCurve(imls, np.zeros_like(imls), gmpe.imt, site.name)

    dist = site_distances(site, lons, lats, depths, gmpe.distance_type)
    if max_distance_km is not None:
        keep = dist <= max_distance_km
        mags, rates, dist = mags[keep], rates[keep], dist[keep]
        if mags.size == 0:
            return HazardCurve(imls, np.zeros_like(imls), gmpe.imt, site.name)

    mean_ln, sigma_ln = gmpe.get_mean_stddev(mags, dist, site.vs30)
    poe = exceedance_probability(imls, mean_ln, sigma_ln, truncation)  # (L, K)
    lam = poe @ rates  # (L,)
    return HazardCurve(imls, lam, gmpe.imt, site.name)


def _rupture_arrays(ruptures):
    if not ruptures:
        e = np.array([])
        return e, e, e, e, e
    mags = np.fromiter((r.mag for r in ruptures), float, len(ruptures))
    rates = np.fromiter((r.annual_rate for r in ruptures), float, len(ruptures))
    lons = np.fromiter((r.lon for r in ruptures), float, len(ruptures))
    lats = np.fromiter((r.lat for r in ruptures), float, len(ruptures))
    depths = np.fromiter((r.depth_km for r in ruptures), float, len(ruptures))
    return mags, rates, lons, lats, depths
