"""TDECQ_approx: an approximate, non-standards-conformant stand-in for
Transmitter and Dispersion Eye Closure Quaternary (IEEE 802.3bs Annex 95A).

The normative TDECQ procedure requires a specific 5-tap reference
equalizer, a specific stressed-receiver test methodology, and operates on a
real captured waveform under specific conditions -- none of which this
simulator implements. `compute_tdecq_approx` instead reports, in the same
units (dB) and with the same intuition (how much worse is the eye than what
you'd need to just barely hit the target BER), a much simpler quantity:

    TDECQ_approx_dB = 10*log10(Q_target_linear / Q_measured_linear)

using this run's OWN Rx chain (whatever FFE/DFE/MLSE taps it converged to,
not a fixed 5-tap reference equalizer) and the worst of the 3 PAM4
threshold Qs from `metrics/eye.py`. R10: named `*_approx`, deviation
documented here rather than claimed as standards-compliant.
"""
from __future__ import annotations

import numpy as np

from metrics.ber import q_factor_from_ber


def compute_tdecq_approx(q_measured_linear: float, target_ber: float) -> float:
    if not np.isfinite(q_measured_linear) or q_measured_linear <= 0:
        return float("inf")
    q_target_linear = q_factor_from_ber(target_ber, convention="linear")
    return float(10 * np.log10(q_target_linear / q_measured_linear))
