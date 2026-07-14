"""End-to-end PSHA demo.

Runs the full pipeline on the synthetic catalogue:

    catalogue -> Gutenberg-Richter recurrence
              -> area source (regional seismicity)
              -> GMPE (Boore-Atkinson 2008 PGA)
              -> classical hazard curve at a site
              -> Monte-Carlo hazard curve (cross-check)
              -> design PGA at 475 / 2475 yr
              -> M-R-epsilon disaggregation
              -> 475-yr hazard map over the region

Figures are written to ``examples/output/``.  Run
``python examples/generate_synthetic_catalogue.py`` first (or let this script
generate the catalogue on the fly).
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from psha import (  # noqa: E402
    AreaSource,
    BooreAtkinson2008PGA,
    Site,
    classical_hazard_curve,
    disaggregate,
    fit_recurrence,
    stochastic_hazard_curve,
)
from psha.catalogue import load_catalogue  # noqa: E402
from psha.maps import hazard_map  # noqa: E402
from psha import viz  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "synthetic_catalogue.csv")
OUT = os.path.join(HERE, "output")


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(DATA):
        from generate_synthetic_catalogue import main as gen
        gen(DATA)

    # 1. Catalogue -> recurrence -----------------------------------------
    cat = load_catalogue(DATA)
    fit = fit_recurrence(cat.magnitudes, duration_years=50.0)
    print("Recurrence fit:")
    print(f"  Mc          = {fit.mc:.2f}")
    print(f"  b-value     = {fit.b_val:.3f} +/- {fit.b_err:.3f}")
    print(f"  a-value     = {fit.a_val:.3f}")
    print(f"  rate(M>=Mc) = {fit.rate_above_mc:.3f} /yr  (n={fit.n_above_mc})")

    mfd = fit.to_mfd(max_mag=7.5, min_mag=4.5, bin_width=0.1)
    print(f"  total rate (M>=4.5) = {mfd.total_rate:.4f} /yr")

    # 2. Source model -----------------------------------------------------
    region_lons = [-122.5, -121.0, -121.0, -122.5]
    region_lats = [36.5, 36.5, 38.0, 38.0]
    area = AreaSource(region_lons, region_lats, mfd, depth_km=10.0, spacing_km=10.0)
    print(f"  area source discretised into {area.n_nodes} point sources")

    # 3. GMPE + site ------------------------------------------------------
    gmpe = BooreAtkinson2008PGA(mechanism="strike_slip")
    site = Site(lon=-121.75, lat=37.25, vs30=760.0, name="Test site")

    imls = np.logspace(np.log10(0.001), np.log10(2.0), 40)  # PGA in g

    # 4. Classical hazard curve ------------------------------------------
    classical = classical_hazard_curve(
        site, [area], gmpe, imls, truncation=3.0, max_distance_km=300.0
    )

    # 5. Monte-Carlo hazard curve (independent check) --------------------
    rng = np.random.default_rng(7)
    mc = stochastic_hazard_curve(
        site, [area], gmpe, imls, duration_years=200_000.0,
        truncation=3.0, rng=rng,
    )

    # 6. Design ground motions -------------------------------------------
    pga_475 = classical.iml_at_return_period(475.0)
    pga_2475 = classical.iml_at_return_period(2475.0)
    print("\nDesign PGA at the site (classical):")
    print(f"  475-yr  (10% / 50 yr): {pga_475:.3f} g")
    print(f"  2475-yr ( 2% / 50 yr): {pga_2475:.3f} g")
    print("Monte-Carlo cross-check:")
    print(f"  475-yr : {mc.iml_at_return_period(475.0):.3f} g")
    print(f"  2475-yr: {mc.iml_at_return_period(2475.0):.3f} g")

    # 7. Disaggregation at the 475-yr level ------------------------------
    dis = disaggregate(site, [area], gmpe, pga_475, truncation=3.0,
                       max_distance_km=300.0)
    mbar, rbar, ebar = dis.mean_mag_dist_eps()
    print(f"\nDisaggregation @ {pga_475:.3f} g -> "
          f"controlling (M, R, eps) = ({mbar:.2f}, {rbar:.0f} km, {ebar:.2f})")

    # 8. Figures ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = viz.plot_hazard_curve([classical, mc], labels=["Classical", "Monte-Carlo"])
    ax.figure.savefig(os.path.join(OUT, "hazard_curve.png"), dpi=130,
                      bbox_inches="tight")
    plt.close(ax.figure)

    ax = viz.plot_disaggregation(dis)
    ax.figure.savefig(os.path.join(OUT, "disaggregation.png"), dpi=130,
                      bbox_inches="tight")
    plt.close(ax.figure)

    print("\nComputing 475-yr hazard map (this is the slow step)...")
    hmap = hazard_map(
        [area], gmpe,
        lon_range=(-122.5, -121.0), lat_range=(36.5, 38.0),
        imls=imls, return_period_years=475.0, grid_spacing_deg=0.1,
        max_distance_km=300.0, progress=True,
    )
    ax = viz.plot_hazard_map(hmap, sources=[area])
    ax.plot(site.lon, site.lat, "k*", ms=14, label="site")
    ax.legend()
    ax.figure.savefig(os.path.join(OUT, "hazard_map.png"), dpi=130,
                      bbox_inches="tight")
    plt.close(ax.figure)

    print(f"\nFigures written to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
