"""DAC model: ELECTRICAL_NORM -> ELECTRICAL_V (§6.5).

Stages, applied in order and each logged separately:
  1. scale to volts + full-scale clip to +/-Vpp/2
  2. uniform mid-tread quantization at 2**ENOB levels
  3. resample to the DAC's native rate (with anti-alias filtering) then
     zero-order-hold back onto the simulation grid -- this is what produces
     the physical sinc(f/fs) roll-off, rather than an explicit sinc filter
  4. per-DAC-sample clock jitter (Farrow-1 approximation, see dsp_utils)
  5. DAC analog (driver) bandwidth: 4th-order Bessel-Thomson lowpass
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import (apply_causal_filter, apply_timing_jitter_approx,
                             bessel_lowpass_approx, capture_eye_trace,
                             group_delay_samples, resample_rational,
                             sinc_rolloff_loss_dB, zero_order_hold_upsample)
from core.signal import Domain, LogEntry, Signal


class DAC:
    def __init__(self, cfg):
        self.cfg = cfg

    def convert(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.ELECTRICAL_NORM)
        t0 = time.perf_counter()
        tx = self.cfg.transmitter
        checks = PhysicsCheck("DAC")
        diagnostics = {}

        half_vpp = tx.dac_fullscale_Vpp / 2.0

        # --- 1. scale + clip ---
        v = sig.data.real.astype(float) * half_vpp
        clipped_frac = float(np.mean(np.abs(v) > half_vpp))
        v_clipped = np.clip(v, -half_vpp, half_vpp)
        checks.assert_true(
            "clipping_fraction",
            clipped_frac < 0.01,
            "more than 1% of DAC samples are clipped at full scale",
            severity="warn", value=clipped_frac, threshold=0.01,
        )
        diagnostics["clipped_fraction"] = clipped_frac

        # --- 2. quantization ---
        enob = tx.dac_enob
        n_levels = 2 ** round(enob)
        delta = tx.dac_fullscale_Vpp / n_levels
        v_quant = delta * np.round(v_clipped / delta)
        v_quant = np.clip(v_quant, -half_vpp, half_vpp)

        quant_error = v_quant - v_clipped
        sigma_x2 = float(np.var(v_clipped))
        sqnr_analytic_dB = 10 * np.log10(sigma_x2 / (delta ** 2 / 12)) if sigma_x2 > 0 else float("-inf")
        quant_noise_var = float(np.var(quant_error))
        sqnr_measured_dB = 10 * np.log10(sigma_x2 / quant_noise_var) if quant_noise_var > 0 else float("inf")
        checks.assert_true(
            "sqnr_matches_analytic",
            abs(sqnr_measured_dB - sqnr_analytic_dB) <= 1.0,
            "measured quantization SQNR deviates from the analytic "
            "10*log10(sigma_x^2/(Delta^2/12)) prediction by more than 1.0 dB "
            "-- check for clipping or a scaling bug",
            severity="warn", value=sqnr_measured_dB, threshold=sqnr_analytic_dB,
        )
        checks.assert_true(
            "enob_in_useful_range", 4.0 <= enob <= 8.0,
            "dac_enob outside the [4,8] range typical of >=100G-class DACs",
            severity="info", value=enob,
        )
        diagnostics["sqnr_analytic_dB"] = sqnr_analytic_dB
        diagnostics["sqnr_measured_dB"] = sqnr_measured_dB

        # --- 3. resample to dac_fs, then ZOH back to sim grid ---
        if tx.dac_include_zoh:
            up = int(round(sig.fs / tx.dac_fs))
            v_dac_rate = resample_rational(v_quant, sig.fs, tx.dac_fs)
            v_zoh = zero_order_hold_upsample(v_dac_rate, up)
            n = min(len(v_zoh), len(v_quant))
            v_zoh = v_zoh[:n]
            sinc_loss_nyquist_dB = sinc_rolloff_loss_dB(tx.dac_fs / 2, tx.dac_fs)
            diagnostics["sinc_loss_at_dac_nyquist_dB"] = sinc_loss_nyquist_dB
        else:
            v_zoh = v_quant
            n = len(v_quant)

        # --- 4. clock jitter (per DAC-native sample) ---
        if tx.dac_jitter_rms_s > 0:
            jitter_rng = sig.rng.get("dac_jitter")
            up = int(round(sig.fs / tx.dac_fs))
            n_dac_samples = int(np.ceil(n / up))
            jitter_dac_rate = jitter_rng.normal(0.0, tx.dac_jitter_rms_s, size=n_dac_samples)
            jitter_up = np.repeat(jitter_dac_rate, up)[:n]
            v_jittered = apply_timing_jitter_approx(v_zoh[:n], sig.fs, jitter_up)
            f_signal = sig.symbol_rate / 2.0
            snr_jitter_dB = -20 * np.log10(2 * np.pi * f_signal * tx.dac_jitter_rms_s)
            diagnostics["snr_jitter_dB_approx"] = snr_jitter_dB
        else:
            v_jittered = v_zoh[:n]

        # --- 5. analog (driver) bandwidth ---
        sos = bessel_lowpass_approx(tx.dac_filter_order, tx.dac_bw_3dB_Hz, sig.fs)
        v_filtered = apply_causal_filter(v_jittered, sos)
        gd = group_delay_samples(sos, sig.fs)

        sig.data = v_filtered
        sig.t = sig.t[:n]
        sig.delay_samples += gd
        sig.set_domain(Domain.ELECTRICAL_V)
        sig.assert_invariants()
        sig.update_power_dBm()

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("DAC")
        sig.log.append(LogEntry(
            block="DAC",
            params={"enob": enob, "fullscale_Vpp": tx.dac_fullscale_Vpp,
                    "bw_3dB_Hz": tx.dac_bw_3dB_Hz, "jitter_rms_s": tx.dac_jitter_rms_s},
            duration_s=time.perf_counter() - t0,
            diagnostics=diagnostics,
        ))
        capture_eye_trace(sig, self.cfg, "03_DAC_Tx_electrical_V")
        return sig
