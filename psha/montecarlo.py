"""Monte-Carlo (stochastic event set) PSHA engine.

Instead of integrating the hazard analytically, we simulate a synthetic
earthquake catalogue spanning many years, draw a ground-motion value for each
event from the GMPE's log-normal distribution, and count exceedances.  As the
simulated duration grows the resulting hazard curve converges to the classical
one -- which makes this an independent check on the analytical engine and the
natural place to add non-Poissonian or correlated behaviour later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import truncnorm

from .geometry import Site
from .gmpe import GMPE
from .hazard import HazardCurve, site_distances
from .sources import Source, collect_ruptures


@dataclass
class EventSet:
    """A simulated catalogue of ground-motion realisations at one site."""

    magnitudes: np.ndarray
    distances_km: np.ndarray
    ground_motions: np.ndarray  # IM in g
    epsilons: np.ndarray
    duration_years: float


def simulate_event_set(
    site: Site,
    sources: Sequence[Source],
    gmpe: GMPE,
    duration_years: float,
    truncation: Optional[float] = 3.0,
    rng: Optional[np.random.Generator] = None,
) -> EventSet:
    """Simulate a stochastic event set and its ground motions at ``site``.

    Events are drawn as a Poisson process: the total number over
    ``duration_years`` is Poisson with mean ``duration * sum(rates)``, and each
    event is assigned to a rupture with probability proportional to its rate.
    Ground motion is ``exp(mean_ln + sigma_ln * epsilon)`` with ``epsilon`` a
    (optionally truncated) standard normal.
    """
    rng = np.random.default_rng() if rng is None else rng
    ruptures = collect_ruptures(sources)
    if not ruptures:
        empty = np.array([])
        return EventSet(empty, empty, empty, empty, duration_years)

    mags = np.fromiter((r.mag for r in ruptures), float, len(ruptures))
    rates = np.fromiter((r.annual_rate for r in ruptures), float, len(ruptures))
    lons = np.fromiter((r.lon for r in ruptures), float, len(ruptures))
    lats = np.fromiter((r.lat for r in ruptures), float, len(ruptures))
    depths = np.fromiter((r.depth_km for r in ruptures), float, len(ruptures))
    dist = site_distances(site, lons, lats, depths, gmpe.distance_type)

    total_rate = rates.sum()
    n_events = rng.poisson(total_rate * duration_years)
    if n_events == 0:
        empty = np.array([])
        return EventSet(empty, empty, empty, empty, duration_years)

    probs = rates / total_rate
    idx = rng.choice(len(ruptures), size=n_events, p=probs)

    ev_mag = mags[idx]
    ev_dist = dist[idx]
    mean_ln, sigma_ln = gmpe.get_mean_stddev(ev_mag, ev_dist, site.vs30)

    if truncation is None:
        eps = rng.standard_normal(n_events)
    else:
        eps = truncnorm.rvs(
            -truncation, truncation, size=n_events, random_state=rng
        )
    gm = np.exp(mean_ln + sigma_ln * eps)
    return EventSet(ev_mag, ev_dist, gm, eps, duration_years)


def stochastic_hazard_curve(
    site: Site,
    sources: Sequence[Source],
    gmpe: GMPE,
    imls: np.ndarray,
    duration_years: float = 100_000.0,
    truncation: Optional[float] = 3.0,
    rng: Optional[np.random.Generator] = None,
    event_set: Optional[EventSet] = None,
) -> HazardCurve:
    """Monte-Carlo hazard curve: exceedance counts / simulated duration.

    Pass a pre-computed ``event_set`` to reuse one simulation across several
    analyses; otherwise one is generated with ``simulate_event_set``.
    """
    imls = np.asarray(imls, float)
    if event_set is None:
        event_set = simulate_event_set(
            site, sources, gmpe, duration_years, truncation, rng
        )
    gm = event_set.ground_motions
    if gm.size == 0:
        return HazardCurve(imls, np.zeros_like(imls), gmpe.imt, site.name)
    # Count events exceeding each level; divide by duration for an annual rate.
    counts = (gm[None, :] > imls[:, None]).sum(axis=1)
    rates = counts / event_set.duration_years
    return HazardCurve(imls, rates, gmpe.imt, site.name)
