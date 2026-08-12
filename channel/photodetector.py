"""Photodetector + TIA: OPTICAL_FIELD -> PHOTOCURRENT_A.

This is the block the original build spec was truncated in the middle of
(it stops at "Implement shot..."); everything below is self-designed to the
same standard as the rest of the codebase (cited formulas, config-driven
constants, R1-R10), using the PD/TIA config fields §5.2 already supplies
(`pd_responsivity_A_W`, `pd_bandwidth_Hz`, `pd_dark_current_A`,
`tia_input_noise_pA_rtHz`, `pd_noise_sources`).

Square-law direct detection:
    I_signal(t) = R * |E(t)|^2 + I_dark        [A]   (R = responsivity, A/W)

Shot noise (Poisson photocurrent, Gaussian-approximated -- valid at the high
photocurrents/rates here; Personick, "Receiver Design for Digital Fiber
Optic Communication Systems," BSTJ 1973):
    sigma_shot^2(t) = 2*q*(I_signal(t) + I_dark) * B     [A^2]

TIA input-referred current noise (flat spectral density, standard TIA
noise-model convention, e.g. Agrawal *Fiber-Optic Communication Systems*
ch.4):
    sigma_tia^2 = (i_n)^2 * B     [A^2],   i_n = tia_input_noise_pA_rtHz

Both noise variances are, like the Laser's RIN (§6.6), referenced to the
FULL SIMULATION bandwidth (fs/2) and drawn as white Gaussian noise; the PD/
TIA analog bandwidth filter applied afterwards band-limits them to their
physically correct value naturally, exactly the same pattern used
throughout this codebase (R7: keeps noise streams independent of any later
resampling/filtering choice).
"""
from __future__ import annotations

import time

import numpy as np

from core.checks import PhysicsCheck
from core.constants import Q, K_B, T_ROOM_K
from core.dsp_utils import (apply_causal_filter, bessel_lowpass_approx, capture_eye_trace,
                             group_delay_samples, symbol_center_indices)
from core.signal import Domain, LogEntry, Signal

_PD_FILTER_ORDER = 4  # device-model convention used for every analog stage in this repo


class Photodetector:
    def __init__(self, cfg):
        self.cfg = cfg

    def detect(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.OPTICAL_FIELD)
        t0 = time.perf_counter()
        ch = self.cfg.channel
        checks = PhysicsCheck("Photodetector")
        sources = set(ch.pd_noise_sources)

        p_opt = np.abs(sig.optical_field) ** 2  # W
        i_dark = ch.pd_dark_current_A if "dark" in sources else 0.0
        i_signal = ch.pd_responsivity_A_W * p_opt + i_dark

        b_sim = sig.fs / 2.0
        n = len(i_signal)

        n_shot = np.zeros(n)
        if "shot" in sources:
            shot_rng = sig.rng.get("shot")
            sigma_shot = np.sqrt(np.maximum(2 * Q * (i_signal) * b_sim, 0.0))
            n_shot = shot_rng.normal(0.0, 1.0, size=n) * sigma_shot

        n_tia = np.zeros(n)
        if "tia" in sources:
            tia_rng = sig.rng.get("tia")
            i_n = ch.tia_input_noise_pA_rtHz * 1e-12
            sigma_tia = i_n * np.sqrt(b_sim)
            n_tia = tia_rng.normal(0.0, sigma_tia, size=n)

        i_total_unfiltered = i_signal + n_shot + n_tia

        sos = bessel_lowpass_approx(_PD_FILTER_ORDER, ch.pd_bandwidth_Hz, sig.fs)
        i_filtered = apply_causal_filter(i_total_unfiltered, sos)
        # Filter each additive component separately too (superposition holds
        # exactly for this linear filter) so we can report genuinely
        # *measured* per-source noise levels, not just analytic predictions
        # (R2): both come from the same simulated realization used above.
        shot_filtered = apply_causal_filter(n_shot, sos) if "shot" in sources else None
        tia_filtered = apply_causal_filter(n_tia, sos) if "tia" in sources else None
        gd = group_delay_samples(sos, sig.fs)

        shot_std_A = float(np.std(shot_filtered)) if shot_filtered is not None else 0.0
        tia_std_A = float(np.std(tia_filtered)) if tia_filtered is not None else 0.0
        dominant = "shot" if shot_std_A >= tia_std_A else "tia"

        # --- capture payload-region samples for eye-diagram / constellation
        # plots (visualization only -- R2: this readout of already-simulated
        # arrays feeds no BER/metric computation). Field is captured pre-PD-
        # filter (its own delay_samples alignment); photocurrent is captured
        # post-PD-filter, using delay_samples AFTER `gd` is added below, so
        # each is aligned to the array it's actually drawn from. ---
        plots_cfg = self.cfg.plots
        start_sym = sig.preamble_len_sym
        n_capture = max(0, min(plots_cfg.max_eye_traces, len(sig.symbols) - start_sym))
        if n_capture > 0:
            field_idx = symbol_center_indices(len(sig.symbols), sig.sps, sig.delay_samples,
                                               len(sig.optical_field))[start_sym:start_sym + n_capture]
            sig.metadata["constellation_capture"] = {
                "field": sig.optical_field[field_idx].copy(),
                "symbols": sig.symbols[start_sym:start_sym + len(field_idx)].copy(),
            }

        sig.optical_field = None
        sig.data = i_filtered
        sig.delay_samples += gd
        sig.set_domain(Domain.PHOTOCURRENT_A)
        sig.assert_invariants()
        # This eye is captured pre-Rx-matched-filter/pre-timing-recovery, on a
        # Tx-only-shaped RRC waveform -- only the Tx+Rx matched-filter cascade
        # is Nyquist/zero-ISI, not Tx shaping alone, so a partially open or
        # asymmetric-looking eye here is real signal state, not a bug; compare
        # against receiver/timing_recovery.py's capture to see what timing
        # recovery + (later) equalization still have to fix.
        capture_eye_trace(sig, self.cfg, "06_Photodetector_current")

        sig.metadata["noise_budget"] = sig.metadata.get("noise_budget", {})
        sig.metadata["noise_budget"].update({
            "shot_std_A": shot_std_A, "tia_std_A": tia_std_A,
            "mean_photocurrent_A": float(np.mean(i_signal)),
            "dominant_source": dominant,
        })

        checks.assert_true(
            "mean_photocurrent_positive", float(np.mean(i_filtered)) > 0,
            "mean photocurrent is not positive -- check responsivity/power sign",
            severity="error", value=float(np.mean(i_filtered)),
        )
        checks.assert_true(
            "dark_current_small_vs_signal",
            i_dark < 0.05 * float(np.mean(i_signal)) if float(np.mean(i_signal)) > 0 else True,
            "dark current exceeds 5% of the mean signal photocurrent",
            severity="warn", value=i_dark, threshold=0.05 * float(np.mean(i_signal)),
        )
        checks.info("dominant_noise_source", dominant,
                     f"shot_std={shot_std_A:.3e} A vs tia_std={tia_std_A:.3e} A "
                     "(preliminary, block-local view; see metrics/link_budget.py for the full budget)")

        sig.checks.extend(checks.finalize())
        sig.add_snapshot("Photodetector")
        sig.log.append(LogEntry(
            block="Photodetector",
            params={"responsivity_A_W": ch.pd_responsivity_A_W, "bandwidth_Hz": ch.pd_bandwidth_Hz,
                     "noise_sources": sorted(sources)},
            duration_s=time.perf_counter() - t0,
            diagnostics={"shot_std_A": shot_std_A, "tia_std_A": tia_std_A, "dominant": dominant,
                         "mean_photocurrent_A": float(np.mean(i_signal))},
        ))
        return sig
