"""FEC analyzer: measures pre-FEC BER (payload only, R6) and reports either a
margin against the code's design threshold, or a semi-analytic post-FEC BER
model (R2: always labeled as a model estimate with its assumptions -- never
an unconditional "<1e-15").

Code parameters (IEEE 802.3, clause 91/134/135 KP4/KR4 Reed-Solomon FEC):
  KP4: RS(544,514) over GF(2^10), t=15  (100GBASE-KP4/CP4-class, ~5.8% overhead)
  KR4: RS(528,514) over GF(2^10), t=7   (25/50GBASE-R-class)
  none: no FEC; pre-FEC BER is reported as the final BER.

Semi-analytic RS decoder-failure model (bounded-distance decoding, standard
result -- e.g. Morelos-Zaragoza, *The Art of Error Correcting Coding*):
  p_sym = 1 - (1 - p_bit)^m                (m = bits/GF symbol = 10)
  P_block_fail = sum_{i=t+1}^{n} C(n,i) p_sym^i (1-p_sym)^(n-i)
  post_fec_ber (model estimate) ~= P_block_fail * 0.5
      (a failed RS block is treated as effectively randomizing the ~t
      "excess" errors it could not correct; 0.5 is the standard conservative
      rule-of-thumb bound for a randomized block, NOT a measured quantity)

This model assumes i.i.d. bit errors. `warn_on_burst_errors` flags that this
assumption is violated whenever DFE or MLSE (both of which can propagate/
correlate errors) produced the decisions being analyzed -- in that case the
model is optimistic and should be treated as a lower bound on true post-FEC
BER, not a point estimate (R2, R8).
"""
from __future__ import annotations

import time

from scipy import special

from core.checks import PhysicsCheck
from core.signal import Domain, LogEntry, Signal
from metrics.ber import ber_report

_RS_CODES = {
    "KP4": {"n": 544, "k": 514, "t": 15, "m": 10},
    "KR4": {"n": 528, "k": 514, "t": 7, "m": 10},
}


def _rs_block_failure_probability(p_bit: float, n: int, k: int, t: int, m: int) -> float:
    p_sym = 1.0 - (1.0 - p_bit) ** m
    if p_sym <= 0:
        return 0.0
    if p_sym >= 1:
        return 1.0
    # sum_{i=t+1}^{n} C(n,i) p^i (1-p)^(n-i) = regularized incomplete beta
    # (standard binomial-tail identity), numerically stable for large n.
    return float(special.betainc(t + 1, n - t, p_sym))


class FECAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg

    def evaluate(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.DECIDED_BITS)
        t0 = time.perf_counter()
        fec = self.cfg.fec
        checks = PhysicsCheck("FECAnalyzer")

        n_pre_bits = sig.preamble_len_sym * self.cfg.modulation.bits_per_symbol
        decided_payload = sig.data[n_pre_bits:]
        truth_payload = sig.bits[n_pre_bits:]
        n_errors = int((decided_payload != truth_payload).sum())
        n_trials = len(truth_payload)
        report = ber_report(n_errors, n_trials, self.cfg.metrics.confidence_level)

        result = {
            "pre_fec_ber": report.ber, "n_errors": report.n_errors, "n_trials": report.n_trials,
            "ci_lo": report.ci_lo, "ci_hi": report.ci_hi, "low_confidence": report.low_confidence,
            "code": fec.code, "threshold": fec.pre_fec_ber_threshold,
        }

        margin_dB = None
        if fec.report_margin and report.ber > 0:
            import numpy as np
            margin_dB = 10 * np.log10(fec.pre_fec_ber_threshold / report.ber)
        result["margin_dB"] = margin_dB

        if fec.code != "none" and fec.model == "rs_semianalytic":
            code_params = _RS_CODES.get(fec.code)
            if code_params is None:
                raise ValueError(f"no RS model parameters for fec.code={fec.code!r}")
            p_fail = _rs_block_failure_probability(report.ber, **code_params)
            post_fec_ber_estimate = p_fail * 0.5
            result["rs_block_failure_probability"] = p_fail
            result["post_fec_ber_model_estimate"] = post_fec_ber_estimate
            result["post_fec_ber_is_model_estimate"] = True  # R2: never claim this is measured
            result["rs_code_params"] = code_params

            uses_burst_prone_decisions = self.cfg.receiver.dfe_enabled or self.cfg.receiver.mlse_enabled
            if fec.warn_on_burst_errors and uses_burst_prone_decisions:
                checks.assert_true(
                    "rs_iid_assumption_flagged", False,
                    "the RS semi-analytic model assumes i.i.d. bit errors, but "
                    "DFE and/or MLSE decisions can correlate/propagate errors "
                    "in bursts; treat post_fec_ber_model_estimate as an "
                    "OPTIMISTIC lower bound, not a point estimate",
                    severity="warn",
                )
        elif fec.code != "none" and fec.model == "margin_only":
            result["post_fec_ber_model_estimate"] = None
        else:
            result["post_fec_ber_model_estimate"] = None

        checks.assert_true(
            "ber_statistically_meaningful", not report.low_confidence,
            f"pre-FEC BER is based on only {report.n_errors} observed errors "
            f"(<{20}); treat as LOW-CONFIDENCE / an order-of-magnitude estimate",
            severity="warn", value=report.n_errors, threshold=20,
        )

        sig.metadata["fec_result"] = result
        sig.checks.extend(checks.finalize())
        sig.log.append(LogEntry(
            block="FECAnalyzer",
            params={"code": fec.code, "model": fec.model, "threshold": fec.pre_fec_ber_threshold},
            duration_s=time.perf_counter() - t0,
            diagnostics=result,
        ))
        return sig
