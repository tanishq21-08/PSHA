"""Hazard maps: a return-period ground-motion value on a grid of sites.

A hazard map fixes a return period (say 475 years) and reports the intensity
that is exceeded at that rate at every site in a region.  We build a lon/lat
grid, run a classical hazard calculation at each node, and read the design level
off each curve.  Results are returned as a plain DataFrame and, if geopandas is
installed, as a GeoDataFrame ready for plotting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .geometry import Site
from .gmpe import GMPE
from .hazard import classical_hazard_curve
from .sources import Source


@dataclass
class HazardMap:
    """Return-period intensity on a grid of sites."""

    grid: pd.DataFrame  # columns: lon, lat, iml
    return_period_years: float
    imt: str

    def to_geodataframe(self):
        """Return a GeoDataFrame (requires geopandas)."""
        import geopandas as gpd

        return gpd.GeoDataFrame(
            self.grid.copy(),
            geometry=gpd.points_from_xy(self.grid["lon"], self.grid["lat"]),
            crs="EPSG:4326",
        )

    def pivot(self):
        """Return ``(lon_axis, lat_axis, iml_grid)`` for pcolormesh/contour."""
        piv = self.grid.pivot(index="lat", columns="lon", values="iml")
        return piv.columns.to_numpy(), piv.index.to_numpy(), piv.to_numpy()


def hazard_map(
    sources: Sequence[Source],
    gmpe: GMPE,
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
    imls: np.ndarray,
    return_period_years: float = 475.0,
    grid_spacing_deg: float = 0.2,
    vs30: float = 760.0,
    truncation: Optional[float] = 3.0,
    max_distance_km: Optional[float] = 300.0,
    progress: bool = False,
) -> HazardMap:
    """Compute a return-period hazard map over a rectangular region.

    Parameters
    ----------
    lon_range, lat_range:
        ``(min, max)`` bounds of the map.
    imls:
        Intensity levels for the underlying hazard curves; must span the design
        level or the map value will be NaN.
    return_period_years:
        Return period whose intensity is mapped (475 yr = 10%/50yr by default).
    grid_spacing_deg:
        Map resolution in degrees.
    """
    lons = np.arange(lon_range[0], lon_range[1] + 1e-9, grid_spacing_deg)
    lats = np.arange(lat_range[0], lat_range[1] + 1e-9, grid_spacing_deg)
    rows = []
    total = len(lons) * len(lats)
    n = 0
    for lat in lats:
        for lon in lons:
            site = Site(float(lon), float(lat), vs30=vs30)
            curve = classical_hazard_curve(
                site, sources, gmpe, imls, truncation, max_distance_km
            )
            iml = curve.iml_at_return_period(return_period_years)
            rows.append({"lon": float(lon), "lat": float(lat), "iml": iml})
            n += 1
            if progress and n % max(total // 10, 1) == 0:
                print(f"  hazard map: {n}/{total} sites")
    return HazardMap(pd.DataFrame(rows), return_period_years, gmpe.imt)
