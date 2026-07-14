"""Ground-motion prediction equations (GMPEs / ground-motion models).

A GMPE predicts the (natural-log) median intensity measure -- here peak ground
acceleration, PGA, in units of g -- as a function of magnitude, distance and
site condition, together with the log-normal standard deviation ``sigma`` that
captures aleatory scatter.  PSHA integrates over that scatter, so the object a
GMPE must return is ``(mean_ln, sigma_ln)``.

Two models are provided:

* :class:`ParametricGMPE` -- a transparent, fully owned attenuation form whose
  coefficients you can inspect and change.  Good default for teaching and for
  sanity-checking the engine.
* :class:`BooreAtkinson2008PGA` -- the PGA case of the Boore & Atkinson (2008)
  NGA-West model, including its non-linear site term.  This exercises the same
  interface with a recognised published model.  Validate its numbers against a
  reference implementation (e.g. OpenQuake) before any production use.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class DistanceType(str, Enum):
    """Which source-to-site distance metric a GMPE consumes."""

    REPI = "repi"  # epicentral
    RHYPO = "rhypo"  # hypocentral
    RJB = "rjb"  # Joyner-Boore (surface projection)
    RRUP = "rrup"  # closest to rupture


class GMPE:
    """Abstract ground-motion model.

    Subclasses set :attr:`distance_type` and implement
    :meth:`get_mean_stddev`.
    """

    name: str = "GMPE"
    distance_type: DistanceType = DistanceType.RJB
    imt: str = "PGA"  # intensity measure type; units of g for PGA

    def get_mean_stddev(
        self, mag: np.ndarray, dist_km: np.ndarray, vs30: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean_ln, sigma_ln)`` arrays for the given inputs.

        ``mean_ln`` is the natural log of the median IM (g for PGA); ``sigma_ln``
        is the total log-normal standard deviation.
        """
        raise NotImplementedError


@dataclass
class ParametricGMPE(GMPE):
    """Transparent magnitude-distance attenuation model.

    ``ln PGA[g] = c0 + c1*M + c2*ln(sqrt(R^2 + h^2)) + c3*R``  with constant
    ``sigma_ln``.  The ``sqrt(R^2 + h^2)`` term is a near-source saturation
    (fictitious depth ``h``) that keeps ground motion finite at ``R = 0``.

    The default coefficients are illustrative -- they yield physically plausible
    rock PGA (a few tenths of g in the near field of a M6.5-7) but are not a
    calibrated regional model.  Override them for real work.
    """

    c0: float = -3.20
    c1: float = 0.85
    c2: float = -1.10
    c3: float = -0.0035
    h: float = 6.0
    sigma_ln: float = 0.60
    distance_type: DistanceType = DistanceType.RRUP
    name: str = "ParametricGMPE"
    imt: str = "PGA"

    def get_mean_stddev(self, mag, dist_km, vs30):
        m = np.asarray(mag, float)
        r = np.asarray(dist_km, float)
        reff = np.sqrt(r**2 + self.h**2)
        mean_ln = self.c0 + self.c1 * m + self.c2 * np.log(reff) + self.c3 * reff
        sigma = np.full(np.broadcast(m, r).shape, self.sigma_ln, dtype=float)
        return mean_ln, sigma


class BooreAtkinson2008PGA(GMPE):
    """PGA case of Boore & Atkinson (2008), NGA-West, with non-linear site term.

    Reference: Boore, D.M. and Atkinson, G.M. (2008). "Ground-Motion Prediction
    Equations for the Average Horizontal Component of PGA, PGV, and 5%-Damped
    PSA at Spectral Periods between 0.01 s and 10.0 s." *Earthquake Spectra*
    24(1), 99-138.  Distance metric is Joyner-Boore (``Rjb``); PGA is in g.

    Parameters
    ----------
    mechanism:
        One of ``"unspecified"``, ``"strike_slip"``, ``"normal"``,
        ``"reverse"``.  Selects the magnitude-scaling constant and total sigma.
    """

    name = "BooreAtkinson2008PGA"
    distance_type = DistanceType.RJB
    imt = "PGA"

    # Distance-scaling coefficients (Table 6, PGA row).
    _c1, _c2, _c3 = -0.66050, 0.11970, -0.01151
    _h = 1.35
    _MREF, _RREF = 4.5, 1.0

    # Magnitude-scaling coefficients (Table 7, PGA row).
    _e = {
        "unspecified": -0.53804,
        "strike_slip": -0.50350,
        "normal": -0.75472,
        "reverse": -0.50970,
    }
    _e5, _e6, _e7 = 0.28805, -0.10164, 0.0
    _MH = 6.75

    # Site-amplification coefficients (Table 8, PGA row) and constants.
    _blin, _b1, _b2 = -0.360, -0.640, -0.14
    _a1, _a2, _pga_low = 0.030, 0.090, 0.06  # g
    _V1, _V2, _VREF = 180.0, 300.0, 760.0

    # Total sigma (Table 8): unspecified vs specified mechanism.
    _SIGMA = {
        "unspecified": 0.566,
        "strike_slip": 0.560,
        "normal": 0.560,
        "reverse": 0.560,
    }

    def __init__(self, mechanism: str = "unspecified"):
        if mechanism not in self._e:
            raise ValueError(f"unknown mechanism {mechanism!r}")
        self.mechanism = mechanism

    def _magnitude_term(self, m: np.ndarray) -> np.ndarray:
        e0 = self._e[self.mechanism]
        dm = m - self._MH
        below = e0 + self._e5 * dm + self._e6 * dm**2
        above = e0 + self._e7 * dm
        return np.where(m <= self._MH, below, above)

    def _distance_term(self, m: np.ndarray, rjb: np.ndarray) -> np.ndarray:
        r = np.sqrt(rjb**2 + self._h**2)
        return (self._c1 + self._c2 * (m - self._MREF)) * np.log(r / self._RREF) + (
            self._c3 * (r - self._RREF)
        )

    def _site_term(self, vs30: np.ndarray, pga4nl: np.ndarray) -> np.ndarray:
        vs30 = np.asarray(vs30, float)
        f_lin = self._blin * np.log(vs30 / self._VREF)

        # Non-linear slope bnl(vs30).
        b1, b2, V1, V2, VREF = self._b1, self._b2, self._V1, self._V2, self._VREF
        bnl = np.zeros_like(vs30)
        bnl = np.where(vs30 <= V1, b1, bnl)
        mid = (vs30 > V1) & (vs30 <= V2)
        bnl = np.where(mid, (b1 - b2) * np.log(vs30 / V2) / np.log(V1 / V2) + b2, bnl)
        upper = (vs30 > V2) & (vs30 < VREF)
        bnl = np.where(upper, b2 * np.log(vs30 / VREF) / np.log(V2 / VREF), bnl)
        # vs30 >= VREF -> bnl = 0 (already).

        pga_low, a1, a2 = self._pga_low, self._a1, self._a2
        dx = np.log(a2 / a1)
        dy = bnl * np.log(a2 / pga_low)
        c = (3 * dy - bnl * dx) / dx**2
        d = -(2 * dy - bnl * dx) / dx**3

        pga4nl = np.asarray(pga4nl, float)
        lo = bnl * np.log(pga_low / 0.1)
        smooth = (
            bnl * np.log(pga_low / 0.1)
            + c * np.log(pga4nl / a1) ** 2
            + d * np.log(pga4nl / a1) ** 3
        )
        hi = bnl * np.log(pga4nl / 0.1)
        f_nl = np.where(
            pga4nl <= a1, lo, np.where(pga4nl <= a2, smooth, hi)
        )
        return f_lin + f_nl

    def get_mean_stddev(self, mag, dist_km, vs30):
        m = np.asarray(mag, float)
        rjb = np.asarray(dist_km, float)
        vs30 = np.broadcast_to(np.asarray(vs30, float), np.broadcast(m, rjb).shape)

        fm = self._magnitude_term(m)
        fd = self._distance_term(m, rjb)
        # Reference-rock PGA (Vs30 = 760) drives the non-linear site term.
        pga4nl = np.exp(fm + fd)
        fs = self._site_term(vs30, pga4nl)

        mean_ln = fm + fd + fs
        sigma = np.full(m.shape if m.shape else rjb.shape, self._SIGMA[self.mechanism])
        sigma = np.broadcast_to(sigma, np.broadcast(m, rjb).shape).astype(float)
        return mean_ln, sigma
