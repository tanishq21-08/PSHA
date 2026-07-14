"""Generate a synthetic earthquake catalogue so the demos run with no data.

Events are drawn from a Gutenberg-Richter distribution (known b, rate) over a
fixed time span and scattered over a rectangular region, with a couple of
higher-rate clusters to make the recurrence fit and the hazard map interesting.
The known input parameters let the demos verify that the recurrence module
recovers them.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Known "ground-truth" recurrence used to generate the catalogue.
TRUE_B = 1.0
TRUE_A = 4.5  # log10 N(>=0) per year over the whole region
MC = 3.0
MMAX = 7.5
DURATION_YEARS = 50.0
REGION = dict(lon=(-122.5, -121.0), lat=(36.5, 38.0))


def sample_gr_magnitudes(n, b, mmin, mmax, rng):
    """Inverse-CDF sampling from a truncated-exponential G-R distribution."""
    beta = b * np.log(10.0)
    u = rng.uniform(size=n)
    # F(m) = (1 - e^{-beta (m-mmin)}) / (1 - e^{-beta (mmax-mmin)})
    denom = 1.0 - np.exp(-beta * (mmax - mmin))
    return mmin - np.log(1.0 - u * denom) / beta


def main(out_path=None, seed=42):
    rng = np.random.default_rng(seed)
    rate_above_mc = 10 ** (TRUE_A - TRUE_B * MC)  # events/year with M >= Mc
    n = rng.poisson(rate_above_mc * DURATION_YEARS)

    mags = sample_gr_magnitudes(n, TRUE_B, MC, MMAX, rng)

    # Locations: background + two clusters (a fault-like line and a patch).
    n_bg = n // 2
    n_c1 = n // 4
    n_c2 = n - n_bg - n_c1
    lon = np.concatenate([
        rng.uniform(*REGION["lon"], n_bg),
        rng.normal(-121.6, 0.05, n_c1),                      # patch
        np.linspace(-122.3, -121.9, n_c2) + rng.normal(0, 0.03, n_c2),  # line
    ])
    lat = np.concatenate([
        rng.uniform(*REGION["lat"], n_bg),
        rng.normal(37.5, 0.05, n_c1),
        np.linspace(36.8, 37.7, n_c2) + rng.normal(0, 0.03, n_c2),
    ])
    depth = rng.uniform(4, 15, n)

    t0 = np.datetime64("1974-01-01")
    days = rng.uniform(0, DURATION_YEARS * 365.25, n)
    time = t0 + days.astype("timedelta64[D]")

    df = pd.DataFrame({
        "time": time,
        "lon": lon,
        "lat": lat,
        "depth": depth,
        "mag": np.round(mags, 2),
    }).sort_values("time").reset_index(drop=True)

    if out_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        out_path = os.path.join(here, "..", "data", "synthetic_catalogue.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} events to {os.path.normpath(out_path)}")
    print(f"  true b={TRUE_B}, a={TRUE_A}, Mc={MC}, duration={DURATION_YEARS} yr")
    print(f"  rate(M>=Mc) = {rate_above_mc:.3f} /yr")
    return out_path


if __name__ == "__main__":
    main()
