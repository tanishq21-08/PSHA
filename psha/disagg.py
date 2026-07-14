"""Seismic hazard disaggregation.

A hazard curve tells you *how often* a ground-motion level is exceeded but not
*which* earthquakes drive it.  Disaggregation answers the second question: for a
target level (usually a return-period design motion) it distributes the annual
exceedance rate across bins of magnitude ``M``, distance ``R`` and the
GMPE residual ``epsilon``.  The bin with the largest contribution defines the
"controlling earthquake" used for site-specific studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import norm

from .geometry import Site
from .gmpe import GMPE
from .hazard import site_distances
from .sources import Source, collect_ruptures


@dataclass
class Disaggregation:
    """M-R-epsilon disaggregation of the annual exceedance rate at one level."""

    iml: float
    mag_edges: np.ndarray
    dist_edges: np.ndarray
    eps_edges: np.ndarray
    matrix: np.ndarray  # shape (nM, nR, nEps); annual rate per bin
    total_rate: float

    @property
    def mag_centres(self) -> np.ndarray:
        return 0.5 * (self.mag_edges[:-1] + self.mag_edges[1:])

    @property
    def dist_centres(self) -> np.ndarray:
        return 0.5 * (self.dist_edges[:-1] + self.dist_edges[1:])

    @property
    def eps_centres(self) -> np.ndarray:
        return 0.5 * (self.eps_edges[:-1] + self.eps_edges[1:])

    def marginal_mag_dist(self) -> np.ndarray:
        """(nM, nR) matrix summed over epsilon, normalised to fractions."""
        md = self.matrix.sum(axis=2)
        return md / self.total_rate if self.total_rate > 0 else md

    def mean_mag_dist_eps(self) -> tuple[float, float, float]:
        """Rate-weighted mean (M, R, epsilon) -- the modal-ish design event."""
        w = self.matrix
        if self.total_rate <= 0:
            return float("nan"), float("nan"), float("nan")
        M, R, E = np.meshgrid(
            self.mag_centres, self.dist_centres, self.eps_centres, indexing="ij"
        )
        mbar = float((w * M).sum() / self.total_rate)
        rbar = float((w * R).sum() / self.total_rate)
        ebar = float((w * E).sum() / self.total_rate)
        return mbar, rbar, ebar


def disaggregate(
    site: Site,
    sources: Sequence[Source],
    gmpe: GMPE,
    iml: float,
    mag_bins: Optional[np.ndarray] = None,
    dist_bins: Optional[np.ndarray] = None,
    eps_bins: Optional[np.ndarray] = None,
    truncation: float = 3.0,
    max_distance_km: Optional[float] = None,
) -> Disaggregation:
    """Disaggregate the exceedance rate of ``iml`` by magnitude, distance, epsilon.

    Each rupture contributes ``nu_k * P(eps in bin and Y > iml)`` to the bin
    holding its ``(M, R)``.  The epsilon dimension splits that contribution
    across residual bins, since a given ``iml`` can be reached by a near event
    with a low residual or a far event with a high one.
    """
    ruptures = collect_ruptures(sources)
    mags = np.fromiter((r.mag for r in ruptures), float, len(ruptures))
    rates = np.fromiter((r.annual_rate for r in ruptures), float, len(ruptures))
    lons = np.fromiter((r.lon for r in ruptures), float, len(ruptures))
    lats = np.fromiter((r.lat for r in ruptures), float, len(ruptures))
    depths = np.fromiter((r.depth_km for r in ruptures), float, len(ruptures))
    dist = site_distances(site, lons, lats, depths, gmpe.distance_type)

    if max_distance_km is not None:
        keep = dist <= max_distance_km
        mags, rates, dist = mags[keep], rates[keep], dist[keep]

    if mag_bins is None:
        mag_bins = np.arange(np.floor(mags.min() * 2) / 2, mags.max() + 0.5, 0.5)
    if dist_bins is None:
        dist_bins = np.linspace(0, max(dist.max(), 1.0), 11)
    if eps_bins is None:
        eps_bins = np.linspace(-truncation, truncation, 7)

    mean_ln, sigma_ln = gmpe.get_mean_stddev(mags, dist, site.vs30)
    ln_iml = np.log(iml)
    # epsilon required for each rupture to reach exactly iml.
    eps_star = (ln_iml - mean_ln) / sigma_ln

    denom = norm.cdf(truncation) - norm.cdf(-truncation)

    n_m = len(mag_bins) - 1
    n_r = len(dist_bins) - 1
    n_e = len(eps_bins) - 1
    matrix = np.zeros((n_m, n_r, n_e))

    m_idx = np.clip(np.digitize(mags, mag_bins) - 1, 0, n_m - 1)
    r_idx = np.clip(np.digitize(dist, dist_bins) - 1, 0, n_r - 1)

    for k in range(len(mags)):
        # Probability mass of epsilon in each residual bin AND above eps_star_k,
        # renormalised over the truncation window.
        lo = np.maximum(eps_bins[:-1], eps_star[k])
        hi = eps_bins[1:]
        lo = np.clip(lo, -truncation, truncation)
        hi = np.clip(hi, -truncation, truncation)
        mass = np.clip(norm.cdf(hi) - norm.cdf(lo), 0.0, None) / denom
        matrix[m_idx[k], r_idx[k], :] += rates[k] * mass

    return Disaggregation(
        iml=float(iml),
        mag_edges=np.asarray(mag_bins, float),
        dist_edges=np.asarray(dist_bins, float),
        eps_edges=np.asarray(eps_bins, float),
        matrix=matrix,
        total_rate=float(matrix.sum()),
    )
