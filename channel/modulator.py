"""Electro-optic modulator: OPTICAL_FIELD (CW) -> OPTICAL_FIELD (modulated), §6.7.

MZM (push-pull, sin-law port convention):
    theta(t) = (pi/(2*Vpi)) * (V_bias + v_drive(t))
    E_out(t) = E_in(t) * sqrt(10**(-IL_dB/10)) * sin(theta(t))
    (the ~3 dB quadrature bias loss is emergent from sin^2 at theta_bias=pi/4;
    it is NOT added again as a separate loss term)

    Port-convention note: an MZM's *other* output port follows cos^2(theta)
    instead (theta measured from the same zero); both are equally physically
    valid, they just differ in which side of the null the bias sits on / which
    of the two complementary ports is tapped. sin^2 is used here, not cos^2,
    specifically so this stage is self-consistent with `transmitter/tx_dsp.py`'s
    arcsine predistorter: solving sin^2(theta) = p for theta on the branch
    that increases through quadrature gives theta = arcsin(sqrt(p)) directly,
    which is exactly the §6.4 formula V_k = (2*Vpi/pi)*arcsin(sqrt(p_k)) -
    V_bias. (The cos^2 port would instead need theta = arccos(sqrt(p)), which
    is a different, non-arcsin formula -- using cos^2 here while TxDSP
    predistorts for arcsin would silently invert the linearization.)

EAM (electro-absorption):
    T(V) = 10**(-ER_slope*(V-V0)/10), clipped to [T_min, 1]
    E_out(t) = E_in(t) * sqrt(T(V(t)))

Chirp (both device types, Koyama & Iga adiabatic-chirp form, IEEE J.
Quantum Electron. 24(11), 1988): d(phase)/dt = (alpha/2) * d(ln P)/dt, i.e.
    E_out *= exp(1j * (alpha/2) * ln(P_transmission))
which is exactly zero for a chirp-free push-pull MZM (alpha=0, the default).

Then the field passes through the modulator's E-O bandwidth (Bessel-Thomson
lowpass at modulator_bw_3dB_Hz) -- an approximation of filtering the field
directly rather than solving the traveling-wave electrode response (R10).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.dsp_utils import (apply_causal_filter, bessel_lowpass_approx,
                             capture_eye_trace, group_delay_samples,
                             quadrature_bias_v, symbol_center_indices)
from core.signal import Domain, LogEntry, Signal


class Modulator:
    def __init__(self, cfg):
        self.cfg = cfg

    def modulate(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.OPTICAL_FIELD)
        if sig.optical_field is None or "drive_V" not in sig.metadata:
            raise ValueError("Modulator.modulate() requires a CW field and metadata['drive_V'] from Laser.emit()")
        t0 = time.perf_counter()
        ch = self.cfg.channel
        checks = PhysicsCheck("Modulator")
        v_drive = sig.metadata["drive_V"].real
        il_lin = 10 ** (-ch.modulator_IL_dB / 10.0)
        alpha = ch.modulator_chirp_alpha
        p_in_mean = float(np.mean(np.abs(sig.optical_field) ** 2))

        if ch.modulator_type == "MZM":
            v_bias = quadrature_bias_v(ch)
            v_total = v_bias + v_drive
            checks.assert_true(
                "drive_swing_within_2vpi",
                (np.max(v_total) - np.min(v_total)) < 2 * ch.modulator_Vpi_V,
                "MZM drive peak-to-peak swing exceeds 2*Vpi; the cos(theta) "
                "response wraps and the mapping from drive to transmission "
                "becomes non-monotonic/ambiguous",
                severity="warn",
                value=float(np.max(v_total) - np.min(v_total)), threshold=2 * ch.modulator_Vpi_V,
            )
            theta = (np.pi / (2 * ch.modulator_Vpi_V)) * v_total
            amplitude_transmission = np.sin(theta)
            power_transmission = amplitude_transmission ** 2
        elif ch.modulator_type == "EAM":
            er_slope = ch.eam_extinction_ratio_dB / ch.eam_v_swing_V
            t_db = -er_slope * (v_drive - ch.eam_v0_V)
            t_min = 10 ** (ch.eam_Tmin_dB / 10.0)
            power_transmission = np.clip(10 ** (t_db / 10.0), t_min, 1.0)
            amplitude_transmission = np.sqrt(power_transmission)
        else:
            raise ValueError(f"unknown channel.modulator_type={ch.modulator_type!r}")

        chirp_phase = (alpha / 2.0) * np.log(np.maximum(power_transmission, 1e-12))
        e_out = sig.optical_field * np.sqrt(il_lin) * amplitude_transmission * np.exp(1j * chirp_phase)

        sos = bessel_lowpass_approx(4, ch.modulator_bw_3dB_Hz, sig.fs)
        e_filtered = apply_causal_filter(e_out, sos)
        gd = group_delay_samples(sos, sig.fs)

        sig.optical_field = e_filtered
        sig.data = e_filtered
        sig.delay_samples += gd
        sig.assert_invariants()
        sig.update_power_dBm()

        # --- diagnostics computed at nominal (pre-this-filter delay-correc-
        # ted) symbol centers: ER, OMA, RLM. Informational only -- never used
        # for BER counting (R2). ---
        idx = symbol_center_indices(len(sig.symbols), sig.sps, sig.delay_samples, len(e_filtered))
        n_use = min(len(idx), len(sig.symbols))
        idx = idx[:n_use]
        sym = sig.symbols[:n_use]
        p_inst = np.abs(e_filtered[idx]) ** 2
        level_means = np.array([np.mean(p_inst[sym == k]) if np.any(sym == k) else np.nan for k in range(4)])

        er_dB = oma_w = rlm = float("nan")
        if np.all(np.isfinite(level_means)) and level_means[0] > 0:
            er_dB = 10 * np.log10(level_means[3] / level_means[0])
            oma_w = level_means[3] - level_means[0]
            es = np.diff(level_means)  # [V1-V0, V2-V1, V3-V2]
            span = level_means[3] - level_means[0]
            rlm = float(np.min(3 * es) / span) if span > 0 else float("nan")

        checks.assert_true(
            "extinction_ratio_adequate", (not np.isfinite(er_dB)) or er_dB >= 3.0,
            "measured extinction ratio below 3 dB: severe OMA penalty",
            severity="warn", value=er_dB, threshold=3.0,
        )
        p_out_mean = float(np.mean(np.abs(e_filtered) ** 2))
        checks.assert_true(
            "energy_conservation", p_out_mean <= p_in_mean * il_lin * 1.05,
            "modulator output power exceeds input power * max transmission * "
            "excess loss -- energy is being created, not lost (implementation bug)",
            severity="error", value=p_out_mean, threshold=p_in_mean * il_lin,
        )

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Modulator")
        sig.log.append(LogEntry(
            block="Modulator",
            params={"type": ch.modulator_type, "IL_dB": ch.modulator_IL_dB, "chirp_alpha": alpha},
            duration_s=time.perf_counter() - t0,
            diagnostics={"ER_dB": er_dB, "OMA_W": oma_w, "RLM": rlm, "P_out_avg_W": p_out_mean},
        ))
        capture_eye_trace(sig, self.cfg, "04_Modulator_optical_power", use_intensity=True)
        return sig
