"""compute_metrics(sig, cfg) -> MetricsResult: the single entry point that
assembles BER (with Clopper-Pearson CI, R5), Q-factor, eye metrics,
TDECQ_approx, link budget, FEC result, and PNP result (if applicable) into
one object the simulation runner writes to metrics.json / summary.txt.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from metrics.ber import BERReport, ber_report, q_factor_from_ber, ser_from_ber_gray
from metrics.eye import EyeResult, compute_eye_metrics
from metrics.link_budget import LinkBudgetResult, build_link_budget
from metrics.tdecq import compute_tdecq_approx


@dataclass
class MetricsResult:
    ber: BERReport
    ser_estimate: float
    q_factor_dB: float
    eye: Optional[EyeResult]
    tdecq_approx_dB: Optional[float]
    link_budget: LinkBudgetResult
    fec_result: dict
    pnp_result: Optional[dict]
    warnings_count: int
    errors_count: int

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def compute_metrics(sig, cfg) -> MetricsResult:
    fec_result = sig.metadata.get("fec_result")
    if fec_result is None:
        raise ValueError("compute_metrics requires FECAnalyzer.evaluate() to have run first")

    report = ber_report(fec_result["n_errors"], fec_result["n_trials"], cfg.metrics.confidence_level)
    ser_est = ser_from_ber_gray(report.ber, cfg.modulation.bits_per_symbol)
    q_dB = q_factor_from_ber(report.ber, cfg.metrics.q_factor_convention) if 0 < report.ber < 0.5 else float("nan")

    eye_result = None
    tdecq = None
    if "rx_soft_symbols" in sig.metadata and not sig.metadata.get("rx_soft_symbols_are_hard_decided", False):
        n_pre = sig.preamble_len_sym
        soft = sig.metadata["rx_soft_symbols"][n_pre:]
        decided = sig.metadata["decided_symbols"][n_pre:]
        eye_result = compute_eye_metrics(soft, decided)
        if cfg.metrics.compute_tdecq_approx:
            worst_q = float(np.nanmin(eye_result.q_per_threshold))
            tdecq = compute_tdecq_approx(worst_q, cfg.metrics.eye_target_ber)

    link_budget = build_link_budget(sig)

    n_warn = sum(1 for c in sig.checks if c.severity == "warn" and not c.passed)
    n_err = sum(1 for c in sig.checks if c.severity == "error" and not c.passed)

    return MetricsResult(
        ber=report, ser_estimate=ser_est, q_factor_dB=q_dB, eye=eye_result,
        tdecq_approx_dB=tdecq, link_budget=link_budget, fec_result=fec_result,
        pnp_result=sig.metadata.get("pnp_result"), warnings_count=n_warn, errors_count=n_err,
    )
