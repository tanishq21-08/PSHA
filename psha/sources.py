"""Seismic source model.

Every source type ultimately produces a stream of :class:`Rupture` objects -- a
magnitude, an annual occurrence rate, and a location (with depth).  The hazard
engines never need to know whether a rupture came from a point, an area or a
fault; they just integrate over ruptures.  This mirrors the "point-source
decomposition" used by production engines such as OpenQuake.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Protocol, Sequence, Union

import numpy as np

from .geometry import Site, discretize_polygon, epicentral_distance
from .mfd import EvenlyDiscretizedMFD, TruncatedGRMFD

MFD = Union[TruncatedGRMFD, EvenlyDiscretizedMFD]


@dataclass(frozen=True)
class Rupture:
    """An elementary earthquake scenario with a known annual rate.

    Attributes
    ----------
    mag:
        Magnitude.
    annual_rate:
        Mean annual rate of occurrence (events/year).
    lon, lat, depth_km:
        Hypocentre location.
    """

    mag: float
    annual_rate: float
    lon: float
    lat: float
    depth_km: float


class Source(Protocol):
    """Anything that can enumerate ruptures and report distances to a site."""

    name: str

    def iter_ruptures(self) -> Iterator[Rupture]:
        ...

    def rupture_arrays(self):
        """Return ``(mags, rates, lons, lats, depths)`` as numpy arrays."""
        ...


def _arrays_from_ruptures(ruptures: Sequence[Rupture]):
    if not ruptures:
        empty = np.array([])
        return empty, empty, empty, empty, empty
    mags = np.fromiter((r.mag for r in ruptures), float)
    rates = np.fromiter((r.annual_rate for r in ruptures), float)
    lons = np.fromiter((r.lon for r in ruptures), float)
    lats = np.fromiter((r.lat for r in ruptures), float)
    depths = np.fromiter((r.depth_km for r in ruptures), float)
    return mags, rates, lons, lats, depths


@dataclass
class PointSource:
    """Seismicity concentrated at a single epicentre.

    The MFD is placed entirely at ``(lon, lat, depth_km)``.
    """

    lon: float
    lat: float
    mfd: MFD
    depth_km: float = 10.0
    name: str = "point"

    def iter_ruptures(self) -> Iterator[Rupture]:
        for mag, rate in self.mfd.get_rates():
            if rate > 0:
                yield Rupture(mag, rate, self.lon, self.lat, self.depth_km)

    def rupture_arrays(self):
        return _arrays_from_ruptures(list(self.iter_ruptures()))


@dataclass
class AreaSource:
    """Uniform seismicity distributed over a polygon.

    The polygon is discretised into a regular grid of point sources at
    ``spacing_km``; the source's total MFD is divided equally among them (each
    node's ``a`` is reduced by ``log10(n_nodes)``).  This is the standard way to
    handle distributed seismicity in PSHA.
    """

    polygon_lons: Sequence[float]
    polygon_lats: Sequence[float]
    mfd: TruncatedGRMFD
    depth_km: float = 10.0
    spacing_km: float = 10.0
    name: str = "area"
    _nodes: tuple = field(default=(), init=False, repr=False)

    def _grid(self):
        if not self._nodes:
            lons, lats = discretize_polygon(
                np.asarray(self.polygon_lons, float),
                np.asarray(self.polygon_lats, float),
                self.spacing_km,
            )
            object.__setattr__(self, "_nodes", (lons, lats))
        return self._nodes

    @property
    def n_nodes(self) -> int:
        lons, _ = self._grid()
        return len(lons)

    def iter_ruptures(self) -> Iterator[Rupture]:
        lons, lats = self._grid()
        node_mfd = self.mfd.scaled(1.0 / len(lons))
        node_rates = node_mfd.get_rates()
        for lon, lat in zip(lons, lats):
            for mag, rate in node_rates:
                if rate > 0:
                    yield Rupture(mag, rate, float(lon), float(lat), self.depth_km)

    def rupture_arrays(self):
        return _arrays_from_ruptures(list(self.iter_ruptures()))


@dataclass
class SimpleFaultSource:
    """A fault approximated by a line of epicentres along its trace.

    The trace (a polyline of lon/lat vertices) is resampled at ``spacing_km`` and
    the MFD spread uniformly along it.  This captures the elongated geometry of a
    fault without a full 3-D rupture surface -- adequate for a transparent engine
    and easily upgraded later.
    """

    trace_lons: Sequence[float]
    trace_lats: Sequence[float]
    mfd: TruncatedGRMFD
    depth_km: float = 8.0
    spacing_km: float = 5.0
    name: str = "fault"
    _nodes: tuple = field(default=(), init=False, repr=False)

    def _resample_trace(self):
        if self._nodes:
            return self._nodes
        from .geometry import haversine_km

        lons = np.asarray(self.trace_lons, float)
        lats = np.asarray(self.trace_lats, float)
        if lons.size < 2:
            raise ValueError("fault trace needs at least 2 vertices")
        seg = haversine_km(lons[:-1], lats[:-1], lons[1:], lats[1:])
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        n = max(int(round(total / self.spacing_km)), 1)
        s = np.linspace(0.0, total, n + 1)
        s = 0.5 * (s[:-1] + s[1:])  # midpoints of each segment
        node_lon = np.interp(s, cum, lons)
        node_lat = np.interp(s, cum, lats)
        object.__setattr__(self, "_nodes", (node_lon, node_lat))
        return self._nodes

    @property
    def n_nodes(self) -> int:
        lons, _ = self._resample_trace()
        return len(lons)

    def iter_ruptures(self) -> Iterator[Rupture]:
        lons, lats = self._resample_trace()
        node_mfd = self.mfd.scaled(1.0 / len(lons))
        node_rates = node_mfd.get_rates()
        for lon, lat in zip(lons, lats):
            for mag, rate in node_rates:
                if rate > 0:
                    yield Rupture(mag, rate, float(lon), float(lat), self.depth_km)

    def rupture_arrays(self):
        return _arrays_from_ruptures(list(self.iter_ruptures()))


def collect_ruptures(sources: Sequence[Source]) -> List[Rupture]:
    """Flatten several sources into a single rupture list."""
    out: List[Rupture] = []
    for src in sources:
        out.extend(src.iter_ruptures())
    return out
