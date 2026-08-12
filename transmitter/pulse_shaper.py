"""Pulse shaping: SYMBOLS -> ELECTRICAL_NORM (§6.3).

Upsamples the symbol-index sequence to the simulation sample grid
(fs = sps*symbol_rate) by inserting an impulse train and convolving with the
chosen pulse (RRC, RC, or a rectangular NRZ hold). Uses full (non-trimmed)
convolution so the FIR's own causal group delay is real and gets tracked in
`sig.delay_samples`, rather than silently discarded by a 'same'-mode
convolution.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import capture_eye_trace, measure_bandwidth_hz, occupied_bandwidth_hz, rc_taps, rrc_taps
from core.signal import Domain, LogEntry, Signal
from transmitter.mapper import LEVELS_NORM


class PulseShaper:
    def __init__(self, cfg):
        self.cfg = cfg

    def shape(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.SYMBOLS)
        t0 = time.perf_counter()
        tx = self.cfg.transmitter
        sps = sig.sps
        levels = LEVELS_NORM[sig.data.astype(int)]

        shape = tx.pulse_shape
        leakage_dB = None
        bw3_dB = bw20_dB = None

        if shape == "nrz":
            shaped = np.repeat(levels, sps)
            group_delay = 0.0
        elif shape in ("rrc", "rc"):
            taps = (rrc_taps(tx.pulse_rolloff, tx.pulse_span_symbols, sps) if shape == "rrc"
                    else rc_taps(tx.pulse_rolloff, tx.pulse_span_symbols, sps))
            upsampled = np.zeros(len(levels) * sps)
            upsampled[::sps] = levels
            shaped = np.convolve(upsampled, taps, mode="full")
            group_delay = (len(taps) - 1) / 2.0
            leakage_dB = 20 * np.log10(abs(taps[0]) / np.max(np.abs(taps)))
            bw3_dB, bw20_dB = measure_bandwidth_hz(taps, sig.fs)
        else:
            raise ValueError(f"unknown transmitter.pulse_shape={shape!r}")

        sig.data = shaped
        sig.optical_field = None
        sig.t = np.arange(len(shaped), dtype=float) / sig.fs
        sig.delay_samples += group_delay
        sig.set_domain(Domain.ELECTRICAL_NORM)
        sig.assert_invariants()

        checks = PhysicsCheck("PulseShaper")
        occ_bw = occupied_bandwidth_hz(tx.pulse_rolloff, sig.symbol_rate) if shape != "nrz" else sig.symbol_rate
        checks.assert_true(
            "nyquist_vs_dac",
            occ_bw < self.cfg.transmitter.dac_fs / 2,
            f"occupied bandwidth {occ_bw:.3e} Hz not below dac_fs/2",
            severity="error", value=occ_bw, threshold=self.cfg.transmitter.dac_fs / 2,
        )
        checks.assert_true(
            "nyquist_vs_adc",
            occ_bw < self.cfg.receiver.adc_fs / 2,
            f"occupied bandwidth {occ_bw:.3e} Hz not below adc_fs/2",
            severity="error", value=occ_bw, threshold=self.cfg.receiver.adc_fs / 2,
        )
        if leakage_dB is not None:
            checks.assert_true(
                "stopband_truncation_leakage",
                leakage_dB <= -40.0,
                f"pulse truncated at span_symbols={tx.pulse_span_symbols} before "
                "decaying below -40 dB of its peak tap; increase pulse_span_symbols",
                severity="warn", value=leakage_dB, threshold=-40.0,
            )
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("PulseShaper")
        sig.log.append(LogEntry(
            block="PulseShaper",
            params={"pulse_shape": shape, "rolloff": tx.pulse_rolloff, "span_symbols": tx.pulse_span_symbols},
            duration_s=time.perf_counter() - t0,
            diagnostics={"bw_3dB_Hz": bw3_dB, "bw_20dB_Hz": bw20_dB, "truncation_leakage_dB": leakage_dB,
                         "group_delay_samples": group_delay},
        ))
        capture_eye_trace(sig, self.cfg, "01_PulseShaper_Tx_electrical")
        return sig
