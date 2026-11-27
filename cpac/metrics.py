"""PSS-bin summaries and the three target curves compared in the paper."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bins:
    size: np.ndarray
    count: np.ndarray
    correct: np.ndarray  # Sum of correctness, fractional for sampled decisions.

    @classmethod
    def from_examples(cls, sizes, correctness):
        sizes = np.asarray(sizes)
        values = np.asarray(correctness, dtype=np.float64)
        if sizes.ndim != 1 or sizes.shape != values.shape or not sizes.size:
            raise ValueError("Expected one set size and one correctness value per example")
        if np.any(sizes < 1) or not np.all(sizes == np.floor(sizes)):
            raise ValueError("Set sizes must be positive integers")
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Correctness must be in [0, 1]")
        size, inverse, count = np.unique(sizes, return_inverse=True, return_counts=True)
        return cls(size.astype(int), count, np.bincount(inverse.ravel(), weights=values))

    def retain(self, mass):
        if not 0 < mass <= 1:
            raise ValueError("Retained mass must be in (0, 1]")
        end = np.searchsorted(self.count.cumsum(), mass * self.count.sum()) + 1
        return Bins(self.size[:end], self.count[:end], self.correct[:end])

    @property
    def accuracy(self):
        return self.correct / self.count


def target(size, tau, family):
    k = np.asarray(size, dtype=float)
    if family == "power":
        return k ** (-tau)
    if family == "exponential":
        return np.exp(-tau * (k - 1.0))
    if family == "logarithmic":
        return 1.0 / (1.0 + tau * np.log(k))
    raise ValueError(f"Unknown curve family {family!r}")


def curve_fit(bins, family="power", mass=0.95, tau=None):
    """Fit standard and uniform CP-ECE separately. Errors are returned as fractions."""
    b = bins.retain(mass)
    if tau is None:
        tau = np.arange(1, 1001, dtype=float) / 1000
    tau = np.asarray(tau)
    errors = np.abs(target(b.size[None, :], tau[:, None], family) - b.accuracy)
    standard = (errors * (b.count / b.count.sum())).sum(axis=1)
    uniform = errors.mean(axis=1)
    i = standard.argmin()
    j = uniform.argmin()
    return dict(std_cp_ece=float(standard[i]), uni_cp_ece=float(uniform[j]),
                std_tau=float(tau[i]), uni_tau=float(tau[j]))


def table_metrics(bins, coverage):
    """Report the first four columns in percent and PSS in labels per example."""
    fit = curve_fit(bins)
    return dict(std_cp_ece=100 * fit["std_cp_ece"], uni_cp_ece=100 * fit["uni_cp_ece"],
                accuracy=100 * bins.correct.sum() / bins.count.sum(), coverage=100 * coverage,
                pss=np.average(bins.size, weights=bins.count))
