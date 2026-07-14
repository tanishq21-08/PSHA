"""Geometry helpers: sites, great-circle distances and source-to-site metrics.

Distances are the currency of a GMPE.  For point/area sources we work with
epicentral (``Repi``) and hypocentral (``Rhypo``) distances; ``Rjb`` (Joyner-
Boore, the horizontal distance to the surface projection of the rupture) equals
``Repi`` for a point source and ``Rrup`` equals ``Rhypo``.  Finite faults refine
these.  All great-circle maths uses the haversine formula on a spherical Earth,
which is accurate to well within the uncertainty of a regional hazard model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class Site:
    """A site at which hazard is evaluated.

    Parameters
    ----------
    lon, lat:
        Location in decimal degrees.
    vs30:
        Time-averaged shear-wave velocity in the top 30 m (m/s), used by site
        terms in modern GMPEs.  Defaults to 760 m/s (NEHRP B/C boundary, "rock").
    name:
        Optional label.
    """

    lon: float
    lat: float
    vs30: float = 760.0
    name: str = ""


def haversine_km(
    lon1: float | np.ndarray,
    lat1: float | np.ndarray,
    lon2: float | np.ndarray,
    lat2: float | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in km between two points (degrees), vectorised."""
    lon1, lat1, lon2, lat2 = map(np.radians, np.broadcast_arrays(lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def epicentral_distance(site: Site, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Horizontal (epicentral) distance from ``site`` to point(s)."""
    return haversine_km(site.lon, site.lat, np.asarray(lon), np.asarray(lat))


def hypocentral_distance(
    site: Site, lon: np.ndarray, lat: np.ndarray, depth_km: np.ndarray
) -> np.ndarray:
    """Slant (hypocentral) distance from ``site`` to hypocentre(s)."""
    repi = epicentral_distance(site, lon, lat)
    return np.sqrt(repi**2 + np.asarray(depth_km, float) ** 2)


def discretize_polygon(
    lons: np.ndarray, lats: np.ndarray, spacing_km: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fill a lon/lat polygon with a regular grid of interior points.

    A simple, dependency-free ray-casting point-in-polygon test is used, so this
    works even without shapely.  Grid spacing is approximate (converted from km
    to degrees at the polygon's mean latitude).

    Returns
    -------
    (point_lons, point_lats)
    """
    lons = np.asarray(lons, float)
    lats = np.asarray(lats, float)
    lat0 = float(lats.mean())
    deg_per_km_lat = 1.0 / 111.195
    deg_per_km_lon = 1.0 / (111.195 * max(np.cos(np.radians(lat0)), 1e-6))
    dlon = spacing_km * deg_per_km_lon
    dlat = spacing_km * deg_per_km_lat

    grid_lon = np.arange(lons.min(), lons.max() + dlon, dlon)
    grid_lat = np.arange(lats.min(), lats.max() + dlat, dlat)
    gl, ga = np.meshgrid(grid_lon, grid_lat)
    gl = gl.ravel()
    ga = ga.ravel()

    inside = _points_in_polygon(gl, ga, lons, lats)
    if not np.any(inside):
        # Polygon smaller than the grid spacing: fall back to the centroid.
        return np.array([lons.mean()]), np.array([lats.mean()])
    return gl[inside], ga[inside]


def _points_in_polygon(
    px: np.ndarray, py: np.ndarray, vx: np.ndarray, vy: np.ndarray
) -> np.ndarray:
    """Vectorised ray-casting point-in-polygon test."""
    n = len(vx)
    inside = np.zeros(px.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        cond = ((vy[i] > py) != (vy[j] > py)) & (
            px < (vx[j] - vx[i]) * (py - vy[i]) / (vy[j] - vy[i] + 1e-15) + vx[i]
        )
        inside ^= cond
        j = i
    return inside
