"""PAM4 slicer: SAMPLES_LSB (equalized, sps=1) -> DECIDED_SYMBOLS/DECIDED_BITS.

If MLSE already produced a decided sequence (`sig.metadata['mlse_decided_symbols']`),
that IS the decision -- MLSE's Viterbi search inherently makes the symbol
decision, so there is no separate thresholding step for it. Otherwise this
block estimates the 4 PAM4 decision thresholds (data-aided from the
preamble, R6) and slices.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.signal import Domain, LogEntry, Signal
from transmitter.mapper import GRAY_MAP, LEVELS_NORM


def _bits_for_symbols(symbols: np.ndarray) -> np.ndarray:
    return GRAY_MAP[symbols].reshape(-1)


class Slicer:
    def __init__(self, cfg):
        self.cfg = cfg

    def decide(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SAMPLES_LSB)
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("Slicer")

        sig.metadata["rx_soft_symbols"] = sig.data.real.copy()
        # if MLSE ran, sig.data here is already hard-decided (exact LEVELS_NORM
        # values, zero intra-level spread) -- NOT a true soft/analog decision
        # variable. metrics/eye.py's Q-per-threshold would be meaningless
        # (infinite) on that; flag it so callers know not to trust it.
        sig.metadata["rx_soft_symbols_are_hard_decided"] = "mlse_decided_symbols" in sig.metadata

        if "mlse_decided_symbols" in sig.metadata:
            decided = sig.metadata["mlse_decided_symbols"]
            method_used = "mlse"
            thresholds = None
        else:
            y = sig.data.real
            n_preamble = sig.preamble_len_sym
            if rx.level_recovery == "rlm":
                truth = sig.symbols[:n_preamble]
                y_pre = y[:n_preamble]
                level_means = np.array([np.mean(y_pre[truth == k]) if np.any(truth == k) else np.nan
                                         for k in range(4)])
                checks.assert_true(
                    "rlm_levels_estimated", np.all(np.isfinite(level_means)),
                    "one or more PAM4 levels never occurred in the preamble; "
                    "cannot estimate RLM-based thresholds", severity="error",
                )
                order = np.argsort(level_means)
                sorted_means = level_means[order]
                raw_thresholds = (sorted_means[:-1] + sorted_means[1:]) / 2.0
                # thresholds must be reordered back so thresholds[i] separates
                # symbol i from i+1 in NOMINAL (not sorted-by-value) order;
                # since LEVELS_NORM is monotonic in symbol index, `order`
                # should already equal [0,1,2,3] in the non-degenerate case.
                thresholds = raw_thresholds
                checks.assert_true(
                    "levels_monotonic", np.all(order == np.arange(4)),
                    "estimated PAM4 level means are not monotonic in symbol "
                    "index -- severe distortion or a sign/mapping error",
                    severity="warn", value=order.tolist(),
                )
            elif rx.level_recovery == "fixed_thresholds":
                thresholds = (LEVELS_NORM[:-1] + LEVELS_NORM[1:]) / 2.0
            else:
                raise ValueError(f"unknown receiver.level_recovery={rx.level_recovery!r}")

            decided = np.digitize(y, thresholds)
            method_used = rx.level_recovery

        decided = decided.astype(int)
        n = len(decided)
        n_preamble = min(sig.preamble_len_sym, n)
        payload_symbols = sig.symbols[:n]
        symbol_errors_preamble = int(np.sum(decided[:n_preamble] != payload_symbols[:n_preamble]))

        sig.data = _bits_for_symbols(decided)
        sig.metadata["decided_symbols"] = decided
        sig.set_domain(Domain.DECIDED_BITS, units="-")

        checks.assert_true(
            "preamble_decision_sane", (n_preamble == 0) or (symbol_errors_preamble / max(n_preamble, 1) < 0.5),
            "more than 50% of PREAMBLE symbols were decided incorrectly -- "
            "something upstream is badly broken (this is a training-region "
            "sanity check, not the reported BER, which is payload-only per R6)",
            severity="warn", value=symbol_errors_preamble / max(n_preamble, 1),
        )

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Slicer")
        sig.log.append(LogEntry(
            block="Slicer",
            params={"level_recovery": method_used},
            duration_s=time.perf_counter() - t0,
            diagnostics={"thresholds": None if thresholds is None else thresholds.tolist(),
                         "preamble_symbol_error_rate": symbol_errors_preamble / max(n_preamble, 1)},
        ))
        return sig
