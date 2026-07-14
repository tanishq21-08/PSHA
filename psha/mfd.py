"""Magnitude-frequency distributions (MFDs).

An MFD describes how often earthquakes of each magnitude occur in a source.
The workhorse in PSHA is the *doubly-truncated* Gutenberg-Richter law, which we
discretise into evenly spaced magnitude bins so that the rest of the engine only
ever deals with a list of ``(magnitude, annual_rate)`` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

LOG10 = np.log(10.0)


@dataclass(frozen=True)
class EvenlyDiscretizedMFD:
    """An MFD given directly as bin centres and their annual occurrence rates.

    Parameters
    ----------
    min_mag:
        Centre of the lowest magnitude bin.
    bin_width:
        Magnitude bin width.
    occurrence_rates:
        Annual rate of occurrence (events/year) for each bin, in order of
        increasing magnitude.
    """

    min_mag: float
    bin_width: float
    occurrence_rates: Tuple[float, ...]

    def __post_init__(self) -> None:
        if self.bin_width <= 0:
            raise ValueError("bin_width must be positive")
        if len(self.occurrence_rates) == 0:
            raise ValueError("occurrence_rates must be non-empty")
        if any(r < 0 for r in self.occurrence_rates):
            raise ValueError("occurrence_rates must be non-negative")

    def get_rates(self) -> List[Tuple[float, float]]:
        """Return ``[(mag_bin_centre, annual_rate), ...]``."""
        return [
            (self.min_mag + i * self.bin_width, rate)
            for i, rate in enumerate(self.occurrence_rates)
        ]

    @property
    def total_rate(self) -> float:
        """Total annual rate of events across all bins."""
        return float(sum(self.occurrence_rates))


@dataclass(frozen=True)
class TruncatedGRMFD:
    """Doubly-truncated Gutenberg-Richter magnitude-frequency distribution.

    The cumulative form is ``log10 N(>=m) = a - b*m`` for
    ``min_mag <= m <= max_mag``.  We store the ``a`` and ``b`` values and expose
    the distribution as a set of evenly discretised incremental rates, which is
    exactly what the hazard integral consumes.

    Parameters
    ----------
    min_mag, max_mag:
        Lower and upper truncation magnitudes.
    b_val:
        Gutenberg-Richter b-value.
    a_val:
        Gutenberg-Richter a-value (base-10, for the cumulative ``N(>=0)``).
    bin_width:
        Magnitude discretisation width (default 0.1).
    """

    min_mag: float
    max_mag: float
    b_val: float
    a_val: float
    bin_width: float = 0.1

    def __post_init__(self) -> None:
        if self.min_mag >= self.max_mag:
            raise ValueError("min_mag must be < max_mag")
        if self.b_val <= 0:
            raise ValueError("b_val must be positive")
        if self.bin_width <= 0:
            raise ValueError("bin_width must be positive")

    # ---- constructors ---------------------------------------------------
    @classmethod
    def from_rate(
        cls,
        min_mag: float,
        max_mag: float,
        b_val: float,
        rate_above_min: float,
        bin_width: float = 0.1,
    ) -> "TruncatedGRMFD":
        """Build an MFD from the annual rate of events with ``M >= min_mag``.

        This is usually more natural than specifying ``a`` directly: you observe
        (or assume) ``rate_above_min`` events/year above ``min_mag`` and let the
        b-value shape the distribution.  The implied ``a`` is recovered from
        ``rate_above_min = 10**(a - b*min_mag)``.
        """
        if rate_above_min <= 0:
            raise ValueError("rate_above_min must be positive")
        a_val = np.log10(rate_above_min) + b_val * min_mag
        return cls(min_mag, max_mag, b_val, a_val, bin_width)

    # ---- core -----------------------------------------------------------
    def cumulative_rate(self, mag: float | np.ndarray) -> np.ndarray:
        """Annual rate of events with magnitude >= ``mag`` (unbounded G-R)."""
        return np.power(10.0, self.a_val - self.b_val * np.asarray(mag, float))

    @property
    def total_rate(self) -> float:
        """Annual rate of events in ``[min_mag, max_mag]``."""
        return float(
            self.cumulative_rate(self.min_mag) - self.cumulative_rate(self.max_mag)
        )

    def get_rates(self) -> List[Tuple[float, float]]:
        """Discretise into ``[(mag_bin_centre, annual_rate), ...]``.

        The incremental rate of a bin centred at ``m`` is the cumulative rate at
        its lower edge minus that at its upper edge, i.e. the exact G-R mass in
        ``[m - w/2, m + w/2]``, so summing the bins reproduces ``total_rate``.
        """
        w = self.bin_width
        # Bin centres from min_mag up to (but not exceeding) max_mag.
        n_bins = int(round((self.max_mag - self.min_mag) / w))
        centres = self.min_mag + (np.arange(n_bins) + 0.5) * w
        lower = centres - w / 2.0
        upper = centres + w / 2.0
        # Clip the last edge to max_mag to respect the upper truncation exactly.
        upper = np.minimum(upper, self.max_mag)
        rates = self.cumulative_rate(lower) - self.cumulative_rate(upper)
        return [(float(m), float(r)) for m, r in zip(centres, rates) if r > 0]

    def to_evenly_discretized(self) -> EvenlyDiscretizedMFD:
        rates = self.get_rates()
        centres = [m for m, _ in rates]
        return EvenlyDiscretizedMFD(
            min_mag=centres[0],
            bin_width=self.bin_width,
            occurrence_rates=tuple(r for _, r in rates),
        )

    def scaled(self, factor: float) -> "TruncatedGRMFD":
        """Return a copy with all rates multiplied by ``factor``.

        Scaling rates by ``factor`` shifts ``a`` by ``log10(factor)`` while
        leaving ``b`` and the truncation magnitudes unchanged.  Used to split an
        area source's total rate across its constituent point sources.
        """
        if factor <= 0:
            raise ValueError("factor must be positive")
        return TruncatedGRMFD(
            self.min_mag,
            self.max_mag,
            self.b_val,
            self.a_val + np.log10(factor),
            self.bin_width,
        )

    def magnitude_pdf(self, mag: float | np.ndarray) -> np.ndarray:
        """Probability density of magnitude (truncated exponential).

        ``f(m) = beta * exp(-beta (m - mmin)) / (1 - exp(-beta (mmax - mmin)))``
        with ``beta = b * ln(10)``.
        """
        m = np.asarray(mag, float)
        beta = self.b_val * LOG10
        norm = 1.0 - np.exp(-beta * (self.max_mag - self.min_mag))
        pdf = beta * np.exp(-beta * (m - self.min_mag)) / norm
        pdf = np.where((m < self.min_mag) | (m > self.max_mag), 0.0, pdf)
        return pdf
