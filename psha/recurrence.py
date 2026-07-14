"""Estimate Gutenberg-Richter recurrence parameters from an earthquake catalogue.

Given a catalogue of magnitudes (already declustered and covering a known time
span), we estimate:

* the magnitude of completeness ``Mc`` (maximum-curvature method),
* the b-value via the Aki (1965) / Utsu maximum-likelihood estimator, with the
  Shi & Bolt (1982) standard error,
* the a-value by normalising the observed count above ``Mc`` by the catalogue
  duration.

These are packaged into a :class:`~psha.mfd.TruncatedGRMFD` ready for hazard
calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .mfd import TruncatedGRMFD

LOG10E = np.log10(np.e)


def maximum_curvature_mc(magnitudes: np.ndarray, bin_width: float = 0.1) -> float:
    """Estimate completeness magnitude ``Mc`` by the maximum-curvature method.

    ``Mc`` is taken as the magnitude bin with the largest number of events in the
    non-cumulative frequency-magnitude distribution (the point of maximum
    curvature of the cumulative FMD).  A common correction is to add a small
    offset (~0.2); we return the raw maximum-curvature value and leave any
    correction to the caller.
    """
    mags = np.asarray(magnitudes, float)
    if mags.size == 0:
        raise ValueError("magnitudes is empty")
    lo = np.floor(mags.min() / bin_width) * bin_width
    hi = np.ceil(mags.max() / bin_width) * bin_width + bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    counts, _ = np.histogram(mags, bins=edges)
    centres = edges[:-1] + bin_width / 2.0
    return float(centres[int(np.argmax(counts))])


def aki_utsu_b_value(
    magnitudes: np.ndarray,
    mc: float,
    bin_width: float = 0.1,
) -> tuple[float, float]:
    """Maximum-likelihood b-value (Aki-Utsu) and its Shi & Bolt standard error.

    Only events with ``M >= mc`` are used.  The estimator is

        b = log10(e) / (mean(M) - (Mc - bin_width/2))

    where the ``bin_width/2`` term corrects for magnitude binning.  The standard
    error follows Shi & Bolt (1982).

    Returns
    -------
    (b_value, b_std_error)
    """
    mags = np.asarray(magnitudes, float)
    sample = mags[mags >= mc - 1e-9]
    n = sample.size
    if n < 2:
        raise ValueError("need at least 2 events with M >= mc to estimate b")
    mean_m = sample.mean()
    m_ref = mc - bin_width / 2.0
    denom = mean_m - m_ref
    if denom <= 0:
        raise ValueError("mean magnitude not above reference; check mc/bin_width")
    b = LOG10E / denom
    # Shi & Bolt (1982) standard error.
    var_m = np.sum((sample - mean_m) ** 2) / (n * (n - 1))
    b_err = 2.30 * b**2 * np.sqrt(var_m)
    return float(b), float(b_err)


@dataclass(frozen=True)
class RecurrenceFit:
    """Result of fitting Gutenberg-Richter recurrence to a catalogue."""

    mc: float
    b_val: float
    b_err: float
    a_val: float
    rate_above_mc: float
    duration_years: float
    n_above_mc: int

    def to_mfd(
        self,
        max_mag: float,
        min_mag: Optional[float] = None,
        bin_width: float = 0.1,
    ) -> TruncatedGRMFD:
        """Build a truncated G-R MFD from this fit.

        ``min_mag`` defaults to the completeness magnitude ``Mc``.
        """
        mmin = self.mc if min_mag is None else min_mag
        rate_above_min = float(
            10 ** (self.a_val - self.b_val * mmin)
        )
        return TruncatedGRMFD.from_rate(
            min_mag=mmin,
            max_mag=max_mag,
            b_val=self.b_val,
            rate_above_min=rate_above_min,
            bin_width=bin_width,
        )


def fit_recurrence(
    magnitudes: np.ndarray,
    duration_years: float,
    mc: Optional[float] = None,
    bin_width: float = 0.1,
) -> RecurrenceFit:
    """Fit Gutenberg-Richter recurrence to a catalogue.

    Parameters
    ----------
    magnitudes:
        Event magnitudes (the catalogue should already be declustered and
        span ``duration_years``).
    duration_years:
        Time span of the catalogue in years, used to convert counts to annual
        rates.
    mc:
        Completeness magnitude.  If ``None``, estimated by maximum curvature.
    bin_width:
        Magnitude bin width used by the b-value and Mc estimators.
    """
    mags = np.asarray(magnitudes, float)
    if duration_years <= 0:
        raise ValueError("duration_years must be positive")
    if mc is None:
        mc = maximum_curvature_mc(mags, bin_width)
    b_val, b_err = aki_utsu_b_value(mags, mc, bin_width)
    n_above = int(np.sum(mags >= mc - 1e-9))
    rate_above_mc = n_above / duration_years
    # a from cumulative form: rate_above_mc = 10**(a - b*mc)
    a_val = np.log10(rate_above_mc) + b_val * mc
    return RecurrenceFit(
        mc=float(mc),
        b_val=b_val,
        b_err=b_err,
        a_val=float(a_val),
        rate_above_mc=float(rate_above_mc),
        duration_years=float(duration_years),
        n_above_mc=n_above,
    )
