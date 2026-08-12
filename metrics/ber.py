"""BER counting, Clopper-Pearson confidence intervals, Q-factor, SER (R5).

Every reported BER must carry its observed error count and a 95%
Clopper-Pearson confidence interval (exact, based on the Beta distribution --
Clopper & Pearson, "The use of confidence or fiducial limits illustrated in
the case of the binomial," Biometrika 1934); counts below 20 errors are
flagged LOW-CONFIDENCE (R5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats

LOW_CONFIDENCE_ERROR_COUNT = 20


def count_errors(decided_bits: np.ndarray, truth_bits: np.ndarray) -> tuple[int, int]:
    if len(decided_bits) != len(truth_bits):
        raise ValueError(f"length mismatch: decided={len(decided_bits)} truth={len(truth_bits)}")
    n_errors = int(np.sum(decided_bits != truth_bits))
    return n_errors, len(truth_bits)


def clopper_pearson_interval(n_errors: int, n_trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for a binomial proportion."""
    if n_trials <= 0:
        return (float("nan"), float("nan"))
    alpha = 1.0 - confidence
    lo = stats.beta.ppf(alpha / 2, n_errors, n_trials - n_errors + 1) if n_errors > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, n_errors + 1, n_trials - n_errors) if n_errors < n_trials else 1.0
    return float(lo), float(hi)


@dataclass
class BERReport:
    n_errors: int
    n_trials: int
    ber: float
    ci_lo: float
    ci_hi: float
    confidence: float
    low_confidence: bool


def ber_report(n_errors: int, n_trials: int, confidence: float = 0.95) -> BERReport:
    ber = n_errors / n_trials if n_trials > 0 else float("nan")
    ci_lo, ci_hi = clopper_pearson_interval(n_errors, n_trials, confidence)
    return BERReport(
        n_errors=n_errors, n_trials=n_trials, ber=ber, ci_lo=ci_lo, ci_hi=ci_hi,
        confidence=confidence, low_confidence=n_errors < LOW_CONFIDENCE_ERROR_COUNT,
    )


def q_factor_from_ber(ber: float, convention: str = "20log10") -> float:
    """Q = sqrt(2) * erfcinv(2*BER) (single-threshold-crossing Gaussian model,
    standard optical-communications convention, e.g. Agrawal *Fiber-Optic
    Communication Systems* ch. 4). `convention='20log10'` reports Q in dB
    (20*log10(Q)), matching common industry practice; convention='linear'
    returns Q itself."""
    if not (0 < ber < 0.5):
        return float("nan") if ber <= 0 or ber >= 0.5 else float("nan")
    q_linear = np.sqrt(2) * special.erfcinv(2 * ber)
    if convention == "20log10":
        return float(20 * np.log10(q_linear)) if q_linear > 0 else float("-inf")
    if convention == "linear":
        return float(q_linear)
    raise ValueError(f"unknown q_factor convention {convention!r}")


def ser_from_ber_gray(ber: float, bits_per_symbol: int = 2) -> float:
    """SER ~= BER * bits_per_symbol at high SNR for a Gray-coded constellation
    (each symbol error is, overwhelmingly, a single-bit error to an adjacent
    level -- see transmitter/mapper.py docstring)."""
    return min(ber * bits_per_symbol, 1.0)
