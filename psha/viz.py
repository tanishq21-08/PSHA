"""Plotting helpers for hazard curves, disaggregation and hazard maps.

All functions accept an optional Matplotlib ``ax`` and return it, so they compose
into multi-panel figures.  Nothing here is imported at package load, keeping the
core engine free of a hard Matplotlib dependency at import time.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .disagg import Disaggregation
from .hazard import HazardCurve
from .maps import HazardMap


def plot_hazard_curve(
    curves: HazardCurve | Sequence[HazardCurve],
    ax=None,
    labels: Optional[Sequence[str]] = None,
    return_periods: Sequence[float] = (475.0, 2475.0),
):
    """Plot one or more hazard curves (log-log) with return-period guides."""
    import matplotlib.pyplot as plt

    if isinstance(curves, HazardCurve):
        curves = [curves]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5))

    for i, c in enumerate(curves):
        label = labels[i] if labels else (c.site_name or f"curve {i+1}")
        ax.loglog(c.imls, c.rates, marker="o", ms=3, lw=1.5, label=label)

    for tr in return_periods:
        ax.axhline(1.0 / tr, color="0.6", ls="--", lw=0.8)
        ax.text(
            ax.get_xlim()[0], 1.0 / tr, f" {int(tr)} yr",
            va="bottom", ha="left", fontsize=8, color="0.4",
        )

    imt = curves[0].imt
    ax.set_xlabel(f"{imt} (g)")
    ax.set_ylabel("Mean annual rate of exceedance")
    ax.set_title("Seismic hazard curve")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend()
    return ax


def plot_disaggregation(disagg: Disaggregation, ax=None):
    """3-D bar chart of the M-R disaggregation (summed over epsilon)."""
    import matplotlib.pyplot as plt  # noqa: F401

    md = disagg.marginal_mag_dist() * 100.0  # percent
    m = disagg.mag_centres
    r = disagg.dist_centres

    if ax is None:
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")

    M, R = np.meshgrid(m, r, indexing="ij")
    xpos = M.ravel()
    ypos = R.ravel()
    zpos = np.zeros_like(xpos)
    dx = (m[1] - m[0]) * 0.9 if len(m) > 1 else 0.4
    dy = (r[1] - r[0]) * 0.9 if len(r) > 1 else 10.0
    dz = md.ravel()
    ax.bar3d(xpos, ypos, zpos, dx, dy, dz, shade=True, color="#4C78A8")
    ax.set_xlabel("Magnitude")
    ax.set_ylabel("Distance (km)")
    ax.set_zlabel("Contribution (%)")
    mbar, rbar, ebar = disagg.mean_mag_dist_eps()
    ax.set_title(
        f"Disaggregation @ {disagg.iml:.3g} g\n"
        f"mean (M, R, eps) = ({mbar:.2f}, {rbar:.0f} km, {ebar:.2f})"
    )
    return ax


def plot_hazard_map(
    hmap: HazardMap,
    ax=None,
    sources=None,
    cmap: str = "YlOrRd",
):
    """Filled-contour hazard map; overplots source outlines if provided."""
    import matplotlib.pyplot as plt

    lon_axis, lat_axis, grid = hmap.pivot()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(lon_axis, lat_axis, grid, levels=15, cmap=cmap)
    cs = ax.contour(lon_axis, lat_axis, grid, levels=8, colors="k", linewidths=0.4)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.2f")
    cbar = ax.figure.colorbar(cf, ax=ax)
    cbar.set_label(f"{hmap.imt} (g)")

    if sources:
        for src in sources:
            plons = getattr(src, "polygon_lons", None)
            if plons is not None:
                lons = list(src.polygon_lons) + [src.polygon_lons[0]]
                lats = list(src.polygon_lats) + [src.polygon_lats[0]]
                ax.plot(lons, lats, "b-", lw=1.2, alpha=0.7)
            tlons = getattr(src, "trace_lons", None)
            if tlons is not None:
                ax.plot(src.trace_lons, src.trace_lats, "k-", lw=2)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{int(hmap.return_period_years)}-year hazard map ({hmap.imt})")
    ax.set_aspect("equal", adjustable="box")
    return ax
