# PSHA Engine

A transparent, from-scratch **Probabilistic Seismic Hazard Analysis** engine in
Python. It implements the classic Cornell (1968) / McGuire (1976) hazard
integral *and* an independent Monte-Carlo (stochastic event set) engine, so the
two cross-validate each other. Every step — recurrence, source decomposition,
ground-motion model, integration — is plain NumPy/SciPy you can read and modify,
making it a clear counterpart to production tools like OpenQuake.

## Pipeline

```
earthquake catalogue
   └─ Gutenberg–Richter recurrence      (psha/recurrence.py, psha/mfd.py)
        └─ seismic sources               (psha/sources.py)
             point / area / simple-fault, decomposed to ruptures
             └─ ground-motion model      (psha/gmpe.py)
                  └─ hazard integral      classical  (psha/hazard.py)
                                          Monte-Carlo (psha/montecarlo.py)
                       └─ hazard curve → design PGA (475 / 2475 yr)
                       └─ disaggregation (psha/disagg.py)
                       └─ hazard map      (psha/maps.py, psha/viz.py)
```

## The math

**Recurrence.** Magnitudes follow the doubly-truncated Gutenberg–Richter law
`log₁₀ N(≥m) = a − b·m` for `m_min ≤ m ≤ m_max`. We estimate the completeness
magnitude `Mc` by maximum curvature, the `b`-value by the Aki–Utsu MLE (with the
Shi & Bolt standard error), and normalise counts above `Mc` by the catalogue
duration to get the annual rate.

**Hazard (classical).** The mean annual rate of exceeding ground-motion level
`y` at a site is

```
λ(Y > y) = Σ_k  ν_k · P(Y > y | m_k, r_k)
```

summed over every rupture `k` (magnitude `m_k`, rate `ν_k`, distance `r_k`).
`P(Y > y | m, r)` is the log-normal survival probability from the GMPE,
optionally truncated at ±ε standard deviations. Discretising sources into
ruptures turns Cornell's double integral over magnitude and distance into this
exact sum.

**Hazard (Monte-Carlo).** Simulate a synthetic catalogue over a long duration
(Poisson in number, rate-weighted in source), draw a log-normal ground motion
per event, and count exceedances. As duration → ∞ this converges to the
classical curve — the engine's built-in validation.

**Return period.** The `T`-year design motion is the `y` with `λ(Y>y) = 1/T`,
read off the curve by log–log interpolation. `475 yr` ≈ 10 % in 50 yr,
`2475 yr` ≈ 2 % in 50 yr.

**Disaggregation.** Splits `λ(Y>y)` across `M`–`R`–ε bins to find the
"controlling earthquake" behind a design level.

## Install

```bash
pip install -r requirements.txt        # numpy, scipy, pandas, matplotlib (+ geopandas for maps)
# or: pip install -e ".[maps,dev]"
```

## Quick start

```python
import numpy as np
from psha import (AreaSource, BooreAtkinson2008PGA, Site,
                  fit_recurrence, classical_hazard_curve)
from psha.catalogue import load_catalogue

cat = load_catalogue("data/synthetic_catalogue.csv")
fit = fit_recurrence(cat.magnitudes, duration_years=50.0)
mfd = fit.to_mfd(max_mag=7.5, min_mag=4.5)

area = AreaSource([-122.5, -121.0, -121.0, -122.5],
                  [36.5, 36.5, 38.0, 38.0], mfd, spacing_km=10.0)

site = Site(lon=-121.75, lat=37.25, vs30=760.0)
gmpe = BooreAtkinson2008PGA(mechanism="strike_slip")
imls = np.logspace(-3, np.log10(2.0), 40)   # PGA in g

curve = classical_hazard_curve(site, [area], gmpe, imls,
                               truncation=3.0, max_distance_km=300.0)
print("475-yr PGA:", curve.iml_at_return_period(475.0), "g")
```

## Run the demo

```bash
python examples/generate_synthetic_catalogue.py   # writes data/synthetic_catalogue.csv
python examples/run_psha.py                        # full pipeline + figures
```

Produces (in `examples/output/`):

- `hazard_curve.png` — classical vs Monte-Carlo hazard curves with return-period guides
- `disaggregation.png` — M–R contribution to the 475-yr level
- `hazard_map.png` — 475-yr PGA over the region

On the bundled synthetic catalogue the recurrence fit recovers the generating
parameters (`b ≈ 0.9` vs true 1.0, `Mc ≈ 3.05` vs 3.0), and the Monte-Carlo
design motions match the classical ones to within a few percent.

## Package layout

| Module | Contents |
|---|---|
| `psha/mfd.py` | truncated G–R and evenly-discretised MFDs |
| `psha/recurrence.py` | `Mc`, Aki–Utsu `b`, `a`, catalogue → MFD |
| `psha/geometry.py` | sites, haversine distances, polygon gridding |
| `psha/sources.py` | point / area / simple-fault sources → ruptures |
| `psha/gmpe.py` | `ParametricGMPE`, `BooreAtkinson2008PGA` |
| `psha/hazard.py` | classical engine, hazard curve, return periods |
| `psha/montecarlo.py` | stochastic event set engine |
| `psha/disagg.py` | M–R–ε disaggregation |
| `psha/maps.py`, `psha/viz.py` | hazard maps and plotting |
| `psha/catalogue.py` | CSV catalogue loader |

## Tests

```bash
pytest -q
```

The suite covers recurrence recovery, GMPE monotonicity and the BA08 reference
site, an **exact** analytic check of the classical hazard for a single rupture,
and classical-vs-Monte-Carlo convergence.

## Notes and next steps

- `BooreAtkinson2008PGA` implements the published functional form (magnitude,
  distance and non-linear site terms) for PGA. Validate its numbers against a
  reference implementation (e.g. OpenQuake) before production use; the framework
  is designed so additional GMPEs and spectral periods drop straight in.
- Sources use point-source decomposition; `Rjb`/`Rrup` equal `Repi`/`Rhypo` per
  node. A full finite-fault rupture surface would refine near-source distances.
- Catalogue declustering is intentionally out of scope — feed an already
  declustered catalogue (e.g. via pyCSEP / Gardner–Knopoff) for rate estimation.
- Aleatory variability is handled via ε-truncation; epistemic uncertainty
  (a logic tree over GMPEs / `Mmax` / `b`) is a natural extension.

## License

MIT
