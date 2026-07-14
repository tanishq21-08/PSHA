"""Earthquake catalogue loading and light preparation.

The engine only needs magnitudes (for recurrence) and, for map studies,
locations.  This module reads a CSV into a tidy structure and offers the small
utilities most PSHA workflows want before fitting recurrence: filtering by
magnitude/time and estimating the catalogue duration.  It deliberately does not
implement declustering -- feed it an already-declustered catalogue (e.g. from
pyCSEP / a Gardner-Knopoff pass) for rate estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Catalogue:
    """A tidy earthquake catalogue."""

    events: pd.DataFrame  # columns: time, lon, lat, depth, mag

    @property
    def magnitudes(self) -> np.ndarray:
        return self.events["mag"].to_numpy(float)

    @property
    def duration_years(self) -> float:
        t = pd.to_datetime(self.events["time"])
        span = (t.max() - t.min()).total_seconds()
        return span / (365.25 * 24 * 3600)

    def filter(
        self,
        min_mag: Optional[float] = None,
        max_mag: Optional[float] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> "Catalogue":
        df = self.events
        if min_mag is not None:
            df = df[df["mag"] >= min_mag]
        if max_mag is not None:
            df = df[df["mag"] <= max_mag]
        if start is not None:
            df = df[pd.to_datetime(df["time"]) >= pd.to_datetime(start)]
        if end is not None:
            df = df[pd.to_datetime(df["time"]) <= pd.to_datetime(end)]
        return Catalogue(df.reset_index(drop=True))

    def __len__(self) -> int:
        return len(self.events)


_COLUMN_ALIASES = {
    "time": ["time", "datetime", "date", "origin_time", "OriginTime"],
    "lon": ["lon", "longitude", "long"],
    "lat": ["lat", "latitude"],
    "depth": ["depth", "depth_km"],
    "mag": ["mag", "magnitude", "m", "mw"],
}


def load_catalogue(path: str) -> Catalogue:
    """Load a catalogue CSV, mapping common column-name variants.

    Recognised columns (case-insensitive): time/datetime, lon/longitude,
    lat/latitude, depth, mag/magnitude/mw.  ``depth`` defaults to 10 km if
    absent.
    """
    raw = pd.read_csv(path)
    lower = {c.lower(): c for c in raw.columns}
    out = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        found = next((lower[a.lower()] for a in aliases if a.lower() in lower), None)
        if found is not None:
            out[canonical] = raw[found]
    if "mag" not in out:
        raise ValueError("catalogue must contain a magnitude column")
    df = pd.DataFrame(out)
    if "depth" not in df:
        df["depth"] = 10.0
    for col in ("lon", "lat"):
        if col not in df:
            df[col] = np.nan
    if "time" not in df:
        df["time"] = pd.NaT
    return Catalogue(df[["time", "lon", "lat", "depth", "mag"]])
