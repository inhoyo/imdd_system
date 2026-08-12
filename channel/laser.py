"""CW laser source: ELECTRICAL_V -> OPTICAL_FIELD (§6.6, §4).

Creates the continuous-wave optical field the modulator will imprint the
drive waveform onto. A CW laser has no chirp -- chirp is a property of the
*modulator* (push-pull MZM: chirp-free; EAM: alpha != 0), not the source; see
`channel/modulator.py`.
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.signal import Domain, LogEntry, Signal


class Laser:
    def __init__(self, cfg):
        self.cfg = cfg

    def emit(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.ELECTRICAL_V)
        if sig.optical_field is not None:
            raise ValueError("Laser.emit() expects sig.optical_field is None (nothing to modulate yet)")
        t0 = time.perf_counter()
        ch = self.cfg.channel

        p0_w = 10 ** (ch.laser_power_dBm / 10.0) * 1e-3

        # --- RIN: relative intensity noise, referenced to the SIMULATION
        # bandwidth (fs/2), NOT any downstream detector bandwidth -- the
        # detector/TIA transfer function band-limits it naturally later. ---
        rin_lin = 10 ** (ch.laser_RIN_dBHz / 10.0)  # 1/Hz
        b_sim = sig.fs / 2.0
        sigma_rel = np.sqrt(rin_lin * b_sim)
        rin_rng = sig.rng.get("laser_rin")
        n_rin = rin_rng.normal(0.0, sigma_rel, size=len(sig.data))
        p_t = np.maximum(p0_w * (1.0 + n_rin), 0.0)

        # --- Wiener phase noise ---
        phase_rng = sig.rng.get("laser_phase")
        dt = 1.0 / sig.fs
        dphi = phase_rng.normal(0.0, np.sqrt(2 * np.pi * ch.laser_linewidth_Hz * dt), size=len(sig.data))
        phi = np.cumsum(dphi)

        field = np.sqrt(p_t) * np.exp(1j * phi)

        sig.metadata["drive_V"] = sig.data.copy()
        sig.optical_field = field
        sig.data = field
        sig.set_domain(Domain.OPTICAL_FIELD)
        sig.update_power_dBm()
        sig.assert_invariants()

        checks = PhysicsCheck("Laser")
        b_rx = ch.pd_bandwidth_Hz
        snr_rin_dB = -10 * np.log10(rin_lin * b_rx)
        checks.assert_true(
            "rin_snr_over_rx_bandwidth", snr_rin_dB >= 20.0,
            "RIN-limited SNR over the receiver bandwidth is below 20 dB; RIN "
            "may be a significant link-budget contributor",
            severity="warn", value=snr_rin_dB, threshold=20.0,
        )
        checks.assert_true(
            "rin_small_signal_valid", sigma_rel <= 0.1,
            "RIN relative-amplitude std exceeds 0.1: the small-signal linear "
            "RIN model (P(t) = P0*(1+n)) may not be valid",
            severity="warn", value=sigma_rel, threshold=0.1,
        )

        tau_c = 1.0 / (np.pi * ch.laser_linewidth_Hz)
        pnp = self.cfg.pnp
        symbol_period = 1.0 / sig.symbol_rate
        tap_period = symbol_period / 2.0 if pnp.tap_spacing == "T/2" else symbol_period
        max_pnp_delay = pnp.n_taps * tap_period
        from core.config import derived_dispersion_ps_nm_km
        from core.constants import C
        d_eff = ch.fiber_D_ps_nm_km if ch.fiber_D_ps_nm_km is not None else derived_dispersion_ps_nm_km(ch)
        d_si = d_eff * 1e-6
        lam_m = ch.wavelength_nm * 1e-9
        occ_bw = (1 + self.cfg.transmitter.pulse_rolloff) * sig.symbol_rate
        cd_delay_spread = abs(d_si) * (ch.fiber_length_km * 1e3) * (lam_m ** 2 * occ_bw / C)
        checks.assert_true(
            "coherence_time_dominates_pnp_delay", tau_c > 10 * max_pnp_delay,
            "laser coherence time is not much greater than the max PNP tap "
            "delay; the optical FIR's coherent-interference assumption may break down",
            severity="warn", value=tau_c, threshold=10 * max_pnp_delay,
        )
        checks.assert_true(
            "coherence_time_dominates_cd_spread", tau_c > 10 * cd_delay_spread,
            "laser coherence time is not much greater than the CD-induced "
            "group-delay spread",
            severity="warn", value=tau_c, threshold=10 * cd_delay_spread,
        )

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Laser")
        sig.log.append(LogEntry(
            block="Laser",
            params={"power_dBm": ch.laser_power_dBm, "RIN_dBHz": ch.laser_RIN_dBHz,
                    "linewidth_Hz": ch.laser_linewidth_Hz},
            duration_s=time.perf_counter() - t0,
            diagnostics={"sigma_rel": float(sigma_rel), "snr_rin_dB": float(snr_rin_dB),
                         "tau_c_s": float(tau_c)},
        ))
        return sig
