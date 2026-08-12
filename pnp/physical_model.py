"""Physical implementation model for the PNP-PIC optical FIR (§2, §9-equivalent
self-designed section -- the original spec is truncated before this point).

A tapped-delay-line optical FIR on N taps, spaced `tap_spacing` (T or T/2)
apart, needs for EACH tap:
  - a delay-line waveguide of length L_k = tap_delay_s * (c/n_g), which has
    its own propagation loss (waveguide_loss_dB_cm * L_k[cm])
  - a phase shifter (fixed insertion loss `phase_shifter_loss_dB`, plus a
    fabrication/thermal phase error `phase_error_std_rad` and amplitude
    error `amplitude_error_std`, both FIXED per tap per run -- drawn once
    from a device, not resampled per sample -- from the `pnp_phase_error`
    RNG stream, R7)
  - a share of the input 1xN splitter and Nx1 combiner insertion loss

This module computes the resulting fixed per-tap complex loss/error factors;
`pnp/optical_equalizer.py` applies them around the trained ideal weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.constants import C


@dataclass
class PNPPhysicalModel:
    n_taps: int
    tap_delay_s: float
    waveguide_length_m: np.ndarray       # per-tap delay-line length [m]
    waveguide_loss_lin: np.ndarray       # per-tap linear power transmission from waveguide loss
    splitter_combiner_loss_lin: float    # linear power transmission, shared across all taps
    phase_shifter_loss_lin: float        # linear power transmission, per tap
    phase_error_rad: np.ndarray          # per-tap fixed fabrication/thermal phase error
    amplitude_error_lin: np.ndarray      # per-tap fixed fabrication amplitude error (multiplicative, ~1)

    def per_tap_passive_factor(self, include_insertion_loss: bool = True) -> np.ndarray:
        """Fixed complex multiplier EACH tap's programmable weight rides on:
        combined amplitude from insertion losses + amplitude error, and a
        fixed unwanted phase offset from fabrication/thermal error.

        `include_insertion_loss=False` (pnp.charge_insertion_loss=False)
        deliberately omits the deterministic waveguide/splitter/combiner/
        phase-shifter loss terms -- an idealized "lossless passive network"
        comparison mode. The config explicitly warns this makes an A/B
        (PNP on vs off) comparison NOT power-matched; that warning is
        surfaced by `pnp/optical_equalizer.py`, not silently here.
        """
        if include_insertion_loss:
            amp = (np.sqrt(self.waveguide_loss_lin) * np.sqrt(self.splitter_combiner_loss_lin)
                   * np.sqrt(self.phase_shifter_loss_lin) * self.amplitude_error_lin)
        else:
            amp = self.amplitude_error_lin
        return amp * np.exp(1j * self.phase_error_rad)

    def total_insertion_loss_dB(self) -> np.ndarray:
        factor = self.per_tap_passive_factor()
        power_lin = np.abs(factor) ** 2
        return -10 * np.log10(np.maximum(power_lin, 1e-30))


def build_physical_model(cfg, rng) -> PNPPhysicalModel:
    pnp = cfg.pnp
    n_taps = pnp.n_taps
    symbol_period = 1.0 / cfg.simulation.symbol_rate
    tap_delay_s = symbol_period / 2.0 if pnp.tap_spacing == "T/2" else symbol_period

    n_g = pnp.waveguide_ng
    v_g = C / n_g
    # tap k's delay line must provide k*tap_delay_s of additional delay
    # relative to tap 0 (a standard binary/uniform tapped-delay-line layout)
    waveguide_length_m = np.arange(n_taps) * tap_delay_s * v_g
    waveguide_length_cm = waveguide_length_m * 100.0
    waveguide_loss_lin = 10 ** (-(pnp.waveguide_loss_dB_cm * waveguide_length_cm) / 10.0)

    if pnp.splitter_combiner_loss_dB is None:
        splitter_combiner_loss_dB = 2 * 10 * np.log10(n_taps)  # 1xN splitter + Nx1 combiner, worst case
    else:
        splitter_combiner_loss_dB = pnp.splitter_combiner_loss_dB
    splitter_combiner_loss_lin = 10 ** (-splitter_combiner_loss_dB / 10.0)
    phase_shifter_loss_lin = 10 ** (-pnp.phase_shifter_loss_dB / 10.0)

    phase_error_rad = rng.normal(0.0, pnp.phase_error_std_rad, size=n_taps) if pnp.phase_error_std_rad > 0 \
        else np.zeros(n_taps)
    amplitude_error_lin = 1.0 + (rng.normal(0.0, pnp.amplitude_error_std, size=n_taps)
                                  if pnp.amplitude_error_std > 0 else np.zeros(n_taps))
    amplitude_error_lin = np.maximum(amplitude_error_lin, 0.0)

    return PNPPhysicalModel(
        n_taps=n_taps, tap_delay_s=tap_delay_s, waveguide_length_m=waveguide_length_m,
        waveguide_loss_lin=waveguide_loss_lin, splitter_combiner_loss_lin=splitter_combiner_loss_lin,
        phase_shifter_loss_lin=phase_shifter_loss_lin, phase_error_rad=phase_error_rad,
        amplitude_error_lin=amplitude_error_lin,
    )
