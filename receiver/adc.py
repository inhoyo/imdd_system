"""ADC model: PHOTOCURRENT_A -> SAMPLES_LSB.

Mirrors the DAC (§6.5) in reverse: analog anti-alias bandwidth, clock
jitter, decimation to the converter's native rate, then uniform mid-tread
quantization. Output is stored as signed integer LSB *codes* (domain
`SAMPLES_LSB`, units "LSB"), not amps -- matching §3.1's domain table.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import (apply_causal_filter, apply_timing_jitter_approx,
                             bessel_lowpass_approx, capture_eye_trace,
                             group_delay_samples, resample_rational)
from core.signal import Domain, LogEntry, Signal

_ADC_FILTER_ORDER = 4


class ADC:
    def __init__(self, cfg):
        self.cfg = cfg

    def convert(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.PHOTOCURRENT_A)
        t0 = time.perf_counter()
        rx = self.cfg.receiver
        checks = PhysicsCheck("ADC")
        diagnostics = {}

        fs_old = sig.fs

        # --- 1. anti-alias analog bandwidth (still at the sim grid rate) ---
        sos_bw = bessel_lowpass_approx(_ADC_FILTER_ORDER, rx.adc_bw_3dB_Hz, fs_old)
        x_filtered = apply_causal_filter(sig.data.real, sos_bw)
        gd_bw_old = group_delay_samples(sos_bw, fs_old)
        delay_old = sig.delay_samples + gd_bw_old

        # --- 2. clock jitter, per native ADC sample, applied on the oversampled grid ---
        up = int(round(fs_old / rx.adc_fs))
        if rx.adc_jitter_rms_s > 0:
            jitter_rng = sig.rng.get("adc_jitter")
            n_adc_est = int(np.ceil(len(x_filtered) / up))
            jitter_per_adc = jitter_rng.normal(0.0, rx.adc_jitter_rms_s, size=n_adc_est)
            jitter_up = np.repeat(jitter_per_adc, up)[:len(x_filtered)]
            x_jittered = apply_timing_jitter_approx(x_filtered, fs_old, jitter_up)
            f_signal = sig.symbol_rate / 2.0
            diagnostics["snr_jitter_dB_approx"] = float(-20 * np.log10(2 * np.pi * f_signal * rx.adc_jitter_rms_s))
        else:
            x_jittered = x_filtered

        # --- 3. decimate to the ADC's native rate (anti-alias via resample_poly) ---
        x_adc_rate = resample_rational(x_jittered, fs_old, rx.adc_fs)
        n = len(x_adc_rate)
        delay_new = delay_old * (rx.adc_fs / fs_old)

        # --- 4. full-scale + quantize ---
        if rx.adc_fullscale_mode == "auto_agc":
            full_scale = float(np.max(np.abs(x_adc_rate))) if n > 0 else 1.0
            if full_scale == 0:
                full_scale = 1.0
        elif rx.adc_fullscale_mode == "fixed":
            if rx.adc_fullscale_A is None:
                raise ValueError("receiver.adc_fullscale_mode='fixed' requires receiver.adc_fullscale_A")
            full_scale = rx.adc_fullscale_A
        else:
            raise ValueError(f"unknown receiver.adc_fullscale_mode={rx.adc_fullscale_mode!r}")

        clipped_frac = float(np.mean(np.abs(x_adc_rate) > full_scale))
        x_clipped = np.clip(x_adc_rate, -full_scale, full_scale)

        enob = rx.adc_enob
        n_levels = 2 ** round(enob)
        delta = 2 * full_scale / n_levels
        codes = np.round(x_clipped / delta)

        quant_error = codes * delta - x_clipped
        sigma_x2 = float(np.var(x_clipped))
        sqnr_analytic_dB = 10 * np.log10(sigma_x2 / (delta ** 2 / 12)) if sigma_x2 > 0 else float("-inf")
        qn_var = float(np.var(quant_error))
        sqnr_measured_dB = 10 * np.log10(sigma_x2 / qn_var) if qn_var > 0 else float("inf")

        checks.assert_true(
            "clipping_fraction", clipped_frac < 0.01,
            "more than 1% of ADC samples are clipped at full scale",
            severity="warn", value=clipped_frac, threshold=0.01,
        )
        checks.assert_true(
            "sqnr_matches_analytic", abs(sqnr_measured_dB - sqnr_analytic_dB) <= 1.0,
            "measured ADC quantization SQNR deviates from the analytic prediction "
            "by more than 1.0 dB", severity="warn", value=sqnr_measured_dB, threshold=sqnr_analytic_dB,
        )
        checks.assert_true(
            "enob_in_useful_range", 4.0 <= enob <= 8.0,
            "adc_enob outside the [4,8] range typical of >=100G-class ADCs",
            severity="info", value=enob,
        )

        sig.data = codes
        sig.optical_field = None
        sig.t = np.arange(n, dtype=float) / rx.adc_fs
        sig.fs = rx.adc_fs
        sig.sps = int(round(rx.adc_fs / sig.symbol_rate))
        sig.delay_samples = delay_new
        sig.set_domain(Domain.SAMPLES_LSB, units="LSB")
        sig.assert_invariants()

        diagnostics.update({
            "full_scale_A": full_scale, "clipped_fraction": clipped_frac,
            "sqnr_analytic_dB": sqnr_analytic_dB, "sqnr_measured_dB": sqnr_measured_dB,
        })
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("ADC")
        sig.log.append(LogEntry(
            block="ADC",
            params={"enob": enob, "adc_fs": rx.adc_fs, "fullscale_mode": rx.adc_fullscale_mode},
            duration_s=time.perf_counter() - t0,
            diagnostics=diagnostics,
        ))
        capture_eye_trace(sig, self.cfg, "07_ADC_pre_timing_recovery")
        return sig
