"""Fiber propagation: attenuation + chromatic dispersion (+ optional SPM), §6.8.

Chromatic dispersion is applied as a linear all-pass filter in the frequency
domain:

    D_eff = S*(lambda-lambda_zero)  [ps/(nm*km)]   (if fiber_D_ps_nm_km is null)
    D_SI  = D_eff * 1e-6                            [s/m^2]
    beta2 = -D_SI * lambda^2 / (2*pi*c)              [s^2/m]
    H_cd(f) = exp( 1j * beta2/2 * (2*pi*f)^2 * L )

Sign convention: `beta2` here follows the usual "anomalous dispersion for
beta2<0" telecom convention (Agrawal, *Nonlinear Fiber Optics*), and the
`+1j` sign in `H_cd` corresponds to `np.fft.fft`'s convention
X(f) = sum x(t) exp(-1j*2*pi*f*t) together with `np.fft.fftfreq` (positive
frequencies indexed first half of the array). With this pairing, positive
(anomalous, beta2<0) or negative (normal, beta2>0) dispersion broadens a
transform-limited pulse symmetrically in time, matching the standard
result that |H_cd(f)|=1 for all f (dispersion never adds or removes energy
by itself -- Parseval-checked below).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.config import derived_dispersion_ps_nm_km
from core.constants import C
from core.dsp_utils import capture_eye_trace, occupied_bandwidth_hz
from core.signal import Domain, LogEntry, Signal


def _cd_transfer_function(n: int, fs: float, beta2: float, length_m: float) -> np.ndarray:
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    return np.exp(1j * (beta2 / 2.0) * (2 * np.pi * freqs) ** 2 * length_m)


def _apply_cd(field: np.ndarray, fs: float, beta2: float, length_m: float, pad: int) -> np.ndarray:
    padded = np.concatenate([np.zeros(pad, dtype=complex), field, np.zeros(pad, dtype=complex)])
    n = len(padded)
    h = _cd_transfer_function(n, fs, beta2, length_m)
    out_padded = np.fft.ifft(np.fft.fft(padded) * h)
    return out_padded[pad: pad + len(field)]


class Fiber:
    def __init__(self, cfg):
        self.cfg = cfg

    def propagate(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.OPTICAL_FIELD)
        t0 = time.perf_counter()
        ch = self.cfg.channel
        checks = PhysicsCheck("Fiber")
        diagnostics = {}

        if ch.polarization_mode == "jones":
            raise NotImplementedError(
                "channel.polarization_mode='jones' (full 2x2 Jones-matrix PMD "
                "propagation) is not implemented; use polarization_mode='scalar'."
            )
        if ch.polarization_mode != "scalar":
            raise ValueError(f"unknown channel.polarization_mode={ch.polarization_mode!r}")

        lam_m = ch.wavelength_nm * 1e-9
        d_eff = ch.fiber_D_ps_nm_km if ch.fiber_D_ps_nm_km is not None else derived_dispersion_ps_nm_km(ch)
        d_si = d_eff * 1e-6  # s/m^2
        beta2 = -d_si * lam_m ** 2 / (2 * np.pi * C)
        length_m = ch.fiber_length_km * 1e3

        # Zero-pad using the FULL simulation bandwidth (fs/2), not just the
        # signal's occupied bandwidth: the pad-region boundary is a
        # discontinuity (zero-field edge) with broadband content, so
        # under-sizing the pad using only the signal's own occupied
        # bandwidth risks residual wrap-around energy leaking back into the
        # kept region. Using fs/2 is conservative and still cheap since CD
        # group-delay spread scales with L, not with B by much at these
        # reaches. (Design choice, R10: not a normative formula, documented
        # here rather than silently assumed.)
        pad = int(np.ceil(abs(beta2) * length_m * 2 * np.pi * (sig.fs / 2) * sig.fs)) + 16
        pad = min(pad, 8 * len(sig.optical_field))  # sanity cap

        field_in = sig.optical_field
        gamma = ch.fiber_gamma_W_km

        if ch.enable_spm:
            half = length_m / 2.0
            e1 = _apply_cd(field_in, sig.fs, beta2, half, pad)
            p_mid = np.abs(e1) ** 2
            phi_nl = (gamma / 1000.0) * p_mid * (length_m)  # gamma[1/W/km] -> 1/W/m via /1000, length_m in m
            e2 = e1 * np.exp(1j * phi_nl)
            field_cd = _apply_cd(e2, sig.fs, beta2, half, pad)
        else:
            field_cd = _apply_cd(field_in, sig.fs, beta2, length_m, pad)

        p_avg_w = float(np.mean(np.abs(field_in) ** 2))
        nl_phase_estimate_rad = gamma * p_avg_w * ch.fiber_length_km

        # --- Parseval energy conservation of the CD-only operator (|H|=1) ---
        padded_in = np.concatenate([np.zeros(pad, dtype=complex), field_in, np.zeros(pad, dtype=complex)])
        h_full = _cd_transfer_function(len(padded_in), sig.fs, beta2, length_m)
        padded_out = np.fft.ifft(np.fft.fft(padded_in) * h_full)
        e_before = float(np.sum(np.abs(padded_in) ** 2))
        e_after = float(np.sum(np.abs(padded_out) ** 2))
        rel_energy_err = abs(e_after - e_before) / e_before if e_before > 0 else 0.0
        checks.assert_true(
            "cd_parseval_energy_conservation", rel_energy_err < 1e-8,
            "the CD-only all-pass filter changed signal energy by more than "
            "1e-8 relative -- FFT/IFFT normalization bug",
            severity="error", value=rel_energy_err, threshold=1e-8,
        )

        atten_dB = ch.fiber_alpha_dB_km * ch.fiber_length_km + ch.connector_loss_dB
        field_out = field_cd * 10 ** (-atten_dB / 20.0)

        sig.optical_field = field_out
        sig.data = field_out
        power_before_dBm = sig.power_dBm
        sig.update_power_dBm()
        power_delta_dB = sig.power_dBm - power_before_dBm
        checks.assert_true(
            "output_power_matches_attenuation", abs(power_delta_dB - (-atten_dB)) < 1e-4,
            "output power did not decrease by exactly alpha*L + connector_loss "
            "(tolerance 1e-4 dB accounts for FFT round-off, which grows slightly "
            "with the CD zero-padding length at long reach)",
            severity="error", value=power_delta_dB, threshold=-atten_dB,
        )

        # --- CD-induced group-delay spread vs UI ---
        occ_bw = occupied_bandwidth_hz(self.cfg.transmitter.pulse_rolloff, sig.symbol_rate)
        delta_lambda_signal = lam_m ** 2 * occ_bw / C
        delta_tau = abs(d_si) * length_m * delta_lambda_signal
        ui = 1.0 / sig.symbol_rate
        checks.assert_true(
            "cd_group_delay_spread_vs_ui", delta_tau <= 0.3 * ui,
            "CD-induced group-delay spread exceeds 0.3 UI; expect measurable "
            "ISI from chromatic dispersion",
            severity="warn", value=delta_tau, threshold=0.3 * ui,
        )

        # --- CD first fading null (headline PNP diagnostic) ---
        if d_si != 0:
            f_null = np.sqrt(C / (2 * abs(d_si) * length_m * lam_m ** 2))
        else:
            f_null = float("inf")
        band_edge = occ_bw  # (1+rolloff)*Rs/2, one-sided
        checks.assert_true(
            "cd_first_null_out_of_band", f_null >= band_edge,
            "the first CD fading null falls IN-BAND: post-PD electrical "
            "equalization alone cannot recover the signal there without "
            "significant noise enhancement -- this is the headline regime "
            "for a pre-PD optical (PNP) equalizer",
            severity="warn", value=f_null, threshold=band_edge,
        )

        # --- PMD (informational only, scalar mode) ---
        dgd_ps = ch.pmd_coeff_ps_sqrtkm * np.sqrt(ch.fiber_length_km)
        ui_ps = ui * 1e12

        diagnostics.update({
            "D_eff_ps_nm_km": d_eff, "beta2_s2_per_m": beta2,
            "f_null_Hz": f_null, "delta_tau_s": delta_tau,
            "nonlinear_phase_estimate_rad": nl_phase_estimate_rad,
            "pmd_dgd_ps": dgd_ps, "ui_ps": ui_ps,
            "atten_dB": atten_dB,
        })

        sig.assert_invariants()
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Fiber")
        sig.log.append(LogEntry(
            block="Fiber",
            params={"length_km": ch.fiber_length_km, "D_eff_ps_nm_km": d_eff,
                    "alpha_dB_km": ch.fiber_alpha_dB_km, "enable_spm": ch.enable_spm},
            duration_s=time.perf_counter() - t0,
            diagnostics=diagnostics,
        ))
        capture_eye_trace(sig, self.cfg, "05_Fiber_optical_power", use_intensity=True)
        return sig
