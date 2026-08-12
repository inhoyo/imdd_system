"""Rx equalization: FFE (T/2, LMS), DFE (decision feedback), MLSE (Viterbi), §6.

Architecture (a documented design decision, R10 -- the original spec cuts off
before specifying exactly how FFE/DFE/MLSE compose):
  1. FFE is always applied first: a T/2-spaced, LMS-trained-on-preamble-only
     (R6) linear equalizer that also performs the T/2 -> T (symbol-rate)
     strobe, i.e. it is where the signal moves from 2 sps to 1 sps.
  2. FFE and DFE are trained SEQUENTIALLY, not jointly: FFE first (target =
     known preamble levels), then DFE alone on the FFE's residual ISI. This
     is a standard, simpler-to-verify initialization strategy (as opposed to
     joint LMS), and is what's implemented here.
  3. MLSE and DFE are alternative ISI-mitigation strategies operating on the
     FFE output; cascading full decision-feedback ISI cancellation and then
     re-estimating the same ISI via Viterbi would be redundant/inconsistent.
     `rx_dsp.py` therefore picks MLSE over DFE when both are enabled
     (mlse_enabled takes priority), and documents why.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.signal import Domain, LogEntry, Signal
from transmitter.mapper import LEVELS_NORM


def _hard_decide(y: np.ndarray) -> np.ndarray:
    """Nearest-level PAM4 hard decision (used internally for DFE feedback
    and MLSE channel estimation bootstrapping -- NOT the official Rx
    decision, which is `receiver/slicer.py`'s job)."""
    d = np.abs(y[:, None] - LEVELS_NORM[None, :])
    return LEVELS_NORM[np.argmin(d, axis=1)]


class FFE:
    """T/2-spaced, LMS-trained-on-preamble FIR equalizer + T/2->T strobe."""

    def __init__(self, cfg):
        self.cfg = cfg

    def equalize(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SAMPLES_LSB)
        if sig.sps != 2:
            raise ValueError(f"FFE expects T/2-spaced input (sps=2), got sps={sig.sps}")
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("FFE")

        n_taps = rx.ffe_taps
        anchor = n_taps // 2
        x = sig.data.real
        d_int = int(round(sig.delay_samples))

        # AC-couple: a plain tapped-delay-line FIR has no bias/intercept term
        # (y = sum w_i*x_i), but the received signal here rides on a large DC
        # pedestal (photocurrent ~ optical power, which is never zero, unlike
        # the zero-mean-ish target PAM4 constellation LEVELS_NORM). Without
        # removing that DC term first, LMS cannot converge to anything
        # sensible -- there is no tap combination that both matches the AC
        # waveform shape AND adds a constant offset. Real receivers do this
        # too (AC-coupling / an explicit DC-restoration loop in the TIA).
        preamble_samples = sig.preamble_len_sym * sig.sps
        preamble_view = x[:preamble_samples] if preamble_samples > 2 else x
        offset = float(np.mean(preamble_view))
        scale = float(np.std(preamble_view))
        if scale == 0:
            scale = 1.0
        xn = (x - offset) / scale

        w = np.zeros(n_taps)
        w[anchor] = 1.0  # identity init: pass the on-time T/2 sample through unmodified
        mu = rx.ffe_mu
        n_preamble_sym = sig.preamble_len_sym
        targets = LEVELS_NORM[sig.symbols[:n_preamble_sym]]

        n_trained = 0
        sq_err_sum = 0.0
        for k in range(n_preamble_sym):
            m = 2 * k + d_int - anchor
            if m < 0 or m + n_taps > len(xn):
                continue
            window = xn[m:m + n_taps]
            y = float(np.dot(w, window))
            e = targets[k] - y
            sq_err_sum += e * e
            w += mu * e * window
            n_trained += 1
        checks.assert_true(
            "ffe_had_training_data", n_trained > n_taps,
            "fewer preamble symbols fit an FFE window than there are taps; "
            "training is under-determined", severity="error", value=n_trained, threshold=n_taps,
        )
        residual_mse = sq_err_sum / n_trained if n_trained > 0 else float("nan")

        corr = np.correlate(xn, w, mode="valid")
        n_symbols_total = len(sig.symbols)
        k_idx = np.arange(n_symbols_total)
        m_idx = 2 * k_idx + d_int - anchor
        valid = (m_idx >= 0) & (m_idx < len(corr))
        if not np.any(valid):
            raise ValueError("FFE: no valid output symbols -- check delay bookkeeping / array lengths")
        first_valid = int(np.argmax(valid))
        last_valid = int(len(valid) - 1 - np.argmax(valid[::-1]))
        y_all = corr[m_idx[first_valid:last_valid + 1]]
        leading_trim, trailing_trim = first_valid, n_symbols_total - 1 - last_valid

        # --- eye-diagram capture (visualization only, R2), T/2-spaced,
        # PRE-decimation: `corr` is the full-rate correlator output --
        # exactly what an oscilloscope would show right after FFE
        # equalization, before the final one-sample-per-symbol strobe
        # discards the rest. This is the meaningful "post-equalizer eye":
        # DFE and MLSE downstream operate on the already-strobed
        # 1-sample/symbol signal, so no further multi-sample eye trace is
        # mathematically available after them (there's nothing between
        # symbols to plot without fabricating it, R2) -- the Rx
        # decision-variable histogram (plots.plot_soft_symbol_histogram)
        # is the correct post-DFE/MLSE analogue instead. ---
        if self.cfg.plots.enabled:
            orig_preamble = sig.preamble_len_sym
            n_capture = max(0, min(self.cfg.plots.max_eye_traces, n_symbols_total - orig_preamble))
            if n_capture > 0:
                half = 2  # T/2 grid: 1 UI = 2 samples
                eye_centers = m_idx[orig_preamble:orig_preamble + n_capture]
                eye_traces = [corr[c - half:c + half] for c in eye_centers
                              if c - half >= 0 and c + half <= len(corr)]
                if eye_traces:
                    sig.metadata.setdefault("eye_captures", []).append({
                        "label": "09_FFE_post_equalization", "traces": np.array(eye_traces),
                        "sps": 2, "units": "-", "domain": "SAMPLES_LSB (post-FFE, T/2)",
                    })

        sig.data = y_all
        sig.symbols = sig.symbols[leading_trim: n_symbols_total - trailing_trim]
        sig.bits = sig.bits[leading_trim * 2: len(sig.bits) - trailing_trim * 2]
        sig.preamble_len_sym = max(0, sig.preamble_len_sym - leading_trim)
        sig.sps = 1
        sig.fs = sig.symbol_rate
        sig.t = np.arange(len(y_all), dtype=float) / sig.fs
        sig.delay_samples = 0.0  # windowing was built around the known on-time sample; see module docstring
        sig.set_domain(Domain.SAMPLES_LSB, units="-")
        sig.assert_invariants()

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("FFE")
        sig.log.append(LogEntry(
            block="FFE", params={"taps": n_taps, "mu": mu},
            duration_s=time.perf_counter() - t0,
            diagnostics={"training_mse": residual_mse, "leading_trim": leading_trim,
                         "trailing_trim": trailing_trim, "tap_weights": w.tolist(),
                         "dc_offset_removed": offset, "ac_scale": scale},
        ))
        return sig


class DFE:
    """Decision-feedback equalizer: taps trained (genie-aided, preamble-only,
    R6) then applied via a real sequential decision-feedback loop over the
    whole signal (so real error propagation is modeled in the payload)."""

    def __init__(self, cfg):
        self.cfg = cfg

    def equalize(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SAMPLES_LSB)
        if sig.sps != 1:
            raise ValueError("DFE expects symbol-rate input (sps=1); run FFE first")
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("DFE")

        n_taps = rx.dfe_taps
        y_ffe = sig.data.real
        n = len(y_ffe)
        n_preamble = sig.preamble_len_sym

        w = np.zeros(n_taps)
        mu = rx.ffe_mu
        targets = LEVELS_NORM[sig.symbols[:n_preamble]]
        history = np.zeros(n_taps)
        for k in range(n_preamble):
            y_dfe = y_ffe[k] - np.dot(w, history)
            e = targets[k] - y_dfe
            w += mu * e * history
            history = np.concatenate(([targets[k]], history[:-1]))

        y_out = np.empty(n)
        decisions = np.empty(n)
        history = np.zeros(n_taps)
        for k in range(n):
            y_dfe = y_ffe[k] - np.dot(w, history)
            y_out[k] = y_dfe
            d = _hard_decide(np.array([y_dfe]))[0]
            decisions[k] = d
            history = np.concatenate(([d], history[:-1]))

        sig.data = y_out
        sig.assert_invariants()

        checks.assert_true(
            "dfe_taps_reasonable", 0 < n_taps < 64,
            "unusual dfe_taps value", severity="info", value=n_taps,
        )
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("DFE")
        sig.log.append(LogEntry(
            block="DFE", params={"taps": n_taps},
            duration_s=time.perf_counter() - t0,
            diagnostics={"tap_weights": w.tolist()},
        ))
        return sig


class MLSE:
    """Viterbi maximum-likelihood sequence estimator over a PAM4 ISI trellis
    with `mlse_memory` symbols of channel memory (4**(memory-1) states).

    Channel taps h[0..memory-1] are estimated by least squares against the
    known preamble (data-aided, R6). Branch metric is squared error (ML
    under the AWGN approximation already used throughout this receiver
    model). Standard Viterbi/Forney formulation (Forney, "Maximum-likelihood
    sequence estimation of digital sequences in the presence of
    intersymbol interference," IEEE Trans. Inf. Theory, 1972).
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def equalize(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SAMPLES_LSB)
        if sig.sps != 1:
            raise ValueError("MLSE expects symbol-rate input (sps=1); run FFE first")
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("MLSE")

        memory = rx.mlse_memory
        M = memory - 1
        n_states = 4 ** M if M > 0 else 1
        y = sig.data.real
        n = len(y)

        if n > rx.mlse_max_symbols:
            checks.assert_true(
                "mlse_within_runtime_guard", False,
                f"payload length {n} exceeds mlse_max_symbols={rx.mlse_max_symbols}; "
                "MLSE skipped (bypassed to FFE-only output) to bound runtime",
                severity="warn", value=n, threshold=rx.mlse_max_symbols,
            )
            sig.checks.extend(checks.finalize())
            sig.log.append(LogEntry(block="MLSE", params={"skipped": True},
                                     duration_s=time.perf_counter() - t0, diagnostics={}))
            return sig

        # --- channel estimation (LS, preamble only, R6) ---
        n_preamble = sig.preamble_len_sym
        levels_pre = LEVELS_NORM[sig.symbols[:n_preamble]]
        n_eq = n_preamble - memory + 1
        if n_eq < memory + 2:
            raise ValueError("preamble too short to estimate the MLSE channel model")
        A = np.zeros((n_eq, memory))
        for i in range(memory):
            A[:, i] = levels_pre[memory - 1 - i: memory - 1 - i + n_eq]
        b = y[memory - 1: memory - 1 + n_eq]
        h, *_ = np.linalg.lstsq(A, b, rcond=None)

        if M == 0:
            decided_levels = _hard_decide(y)
            decided_symbols = np.array([int(np.argmin(np.abs(LEVELS_NORM - v))) for v in decided_levels])
            sig.data = decided_levels
            sig.metadata["mlse_decided_symbols"] = decided_symbols
            sig.checks.extend(checks.finalize())
            sig.add_snapshot("MLSE")
            sig.log.append(LogEntry(block="MLSE", params={"memory": memory, "trivial": True},
                                     duration_s=time.perf_counter() - t0, diagnostics={"h": h.tolist()}))
            return sig

        ns_array = np.arange(n_states)
        a_of_ns = ns_array % 4
        base_of_ns = ns_array // 4
        top_digit = np.arange(4)
        source_states = base_of_ns[:, None] + (4 ** (M - 1)) * top_digit[None, :]  # (S,4)

        # digits of base_of_ns (M-1 digits, base 4) for h[1..M-1] contribution.
        # `h` was estimated against LEVELS_NORM values (see the lstsq fit
        # above, which regresses on `levels_pre`), so every symbol index used
        # here must be mapped through LEVELS_NORM before multiplying by h --
        # using raw 0..3 indices would silently rescale every branch metric.
        p = h[0] * LEVELS_NORM[a_of_ns]
        rem = base_of_ns.copy()
        for i in range(1, M):
            digit = rem % 4
            p = p + h[i] * LEVELS_NORM[digit]
            rem = rem // 4
        y_hat_table = p[:, None] + h[M] * LEVELS_NORM[top_digit][None, :]  # (S,4)

        path_metric = np.zeros(n_states)
        backptr = np.empty((n, n_states), dtype=np.int32)
        for k in range(n):
            branch_metric = (y[k] - y_hat_table) ** 2
            candidate = path_metric[source_states] + branch_metric
            best_t = np.argmin(candidate, axis=1)
            path_metric = candidate[np.arange(n_states), best_t]
            path_metric -= path_metric.min()
            backptr[k] = source_states[np.arange(n_states), best_t]

        state_seq = np.empty(n, dtype=np.int32)
        state_seq[-1] = int(np.argmin(path_metric))
        for k in range(n - 1, 0, -1):
            state_seq[k - 1] = backptr[k, state_seq[k]]
        decided_symbols = a_of_ns[state_seq]
        decided_levels = LEVELS_NORM[decided_symbols]

        sig.data = decided_levels
        sig.metadata["mlse_decided_symbols"] = decided_symbols

        checks.info("mlse_states", n_states, f"memory={memory}")
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("MLSE")
        sig.log.append(LogEntry(
            block="MLSE", params={"memory": memory, "n_states": n_states},
            duration_s=time.perf_counter() - t0,
            diagnostics={"h": h.tolist()},
        ))
        return sig
