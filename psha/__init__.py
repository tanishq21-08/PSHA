"""psha: a transparent, from-scratch Probabilistic Seismic Hazard Analysis engine.

The package implements the classic Cornell (1968) / McGuire (1976) PSHA
formulation and an equivalent Monte-Carlo (stochastic event set) engine, so the
two can be cross-validated against each other.

High-level pipeline::

    catalogue -> Gutenberg-Richter recurrence (MFD)
              -> seismic sources (point / area / fault)
              -> ground-motion model (GMPE)
              -> hazard integral -> hazard curve / return-period map

Typical entry points:

* :class:`psha.mfd.TruncatedGRMFD`               truncated exponential MFD
* :func:`psha.recurrence.fit_recurrence`         fit G-R to a catalogue
* :class:`psha.sources.PointSource` / ``AreaSource`` / ``SimpleFaultSource``
* :class:`psha.gmpe.ParametricGMPE` / ``BooreAtkinson2008PGA``
* :func:`psha.hazard.classical_hazard_curve`     Cornell-McGuire integration
* :func:`psha.montecarlo.stochastic_hazard_curve`  Monte-Carlo hazard
* :func:`psha.disagg.disaggregate`               M-R-epsilon disaggregation
"""

from .mfd import TruncatedGRMFD, EvenlyDiscretizedMFD
from .recurrence import (
    aki_utsu_b_value,
    maximum_curvature_mc,
    fit_recurrence,
    RecurrenceFit,
)
from .geometry import Site, haversine_km
from .sources import PointSource, AreaSource, SimpleFaultSource, Rupture
from .gmpe import GMPE, ParametricGMPE, BooreAtkinson2008PGA, DistanceType
from .hazard import (
    HazardCurve,
    classical_hazard_curve,
    return_period_iml,
)
from .montecarlo import stochastic_hazard_curve, simulate_event_set
from .disagg import disaggregate, Disaggregation

__all__ = [
    "TruncatedGRMFD",
    "EvenlyDiscretizedMFD",
    "aki_utsu_b_value",
    "maximum_curvature_mc",
    "fit_recurrence",
    "RecurrenceFit",
    "Site",
    "haversine_km",
    "PointSource",
    "AreaSource",
    "SimpleFaultSource",
    "Rupture",
    "GMPE",
    "ParametricGMPE",
    "BooreAtkinson2008PGA",
    "DistanceType",
    "HazardCurve",
    "classical_hazard_curve",
    "return_period_iml",
    "stochastic_hazard_curve",
    "simulate_event_set",
    "disaggregate",
    "Disaggregation",
]

__version__ = "0.1.0"
