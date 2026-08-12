"""Tx DSP: arcsine (MZM) linearizer + pre-emphasis FFE, both optional (§6.4).

Operates on the already pulse-shaped ELECTRICAL_NORM waveform (per the §4
pipeline order: PulseShaper runs before TxDSP), i.e. sample-by-sample on the
oversampled, band-limited signal -- matching how a real Tx DSP predistortion
LUT / pre-emphasis filter is applied at the DAC's native sample rate, not on
the discrete symbol levels alone.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import signal as sps

from core.checks import PhysicsCheck
from core.dsp_utils import capture_eye_trace, quadrature_bias_v
from core.signal import Domain, LogEntry, Signal


def _cascade_freq_response(cfg, sig: Signal, n_fft: int):
    """Known linear analog response the Tx electrical path will apply before
    the optical field is formed: DAC analog bandwidth cascaded with the
    modulator's E-O bandwidth (both modeled as Bessel-Thomson lowpasses,
    §6.5/§6.7). This is what pre-emphasis is designed to invert -- it is
    *not* the fiber/PD response, which the transmitter has no access to."""
    from core.dsp_utils import bessel_lowpass_approx
    tx, ch = cfg.transmitter, cfg.channel
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sig.fs)
    sos_dac = bessel_lowpass_approx(tx.dac_filter_order, tx.dac_bw_3dB_Hz, sig.fs)
    sos_mod = bessel_lowpass_approx(4, ch.modulator_bw_3dB_Hz, sig.fs)
    _, h_dac = sps.sosfreqz(sos_dac, worN=freqs, fs=sig.fs)
    _, h_mod = sps.sosfreqz(sos_mod, worN=freqs, fs=sig.fs)
    return freqs, h_dac * h_mod


class TxDSP:
    def __init__(self, cfg):
        self.cfg = cfg

    def process(self, sig: Signal) -> Signal:
        sig.assert_domain(Domain.ELECTRICAL_NORM)
        t0 = time.perf_counter()
        tx = self.cfg.transmitter
        checks = PhysicsCheck("TxDSP")
        diagnostics = {}

        # --- (a) arcsine linearizer ---
        if tx.arcsine_linearize:
            vpi = self.cfg.channel.modulator_Vpi_V
            v_bias = quadrature_bias_v(self.cfg.channel)
            p_target = np.clip((sig.data + 1.0) / 2.0, 0.0, 1.0)
            v_k = (2 * vpi / np.pi) * np.arcsin(np.sqrt(p_target)) - v_bias
            x_pred = v_k / (tx.dac_fullscale_Vpp / 2.0)

            overrange_frac = float(np.mean(np.abs(x_pred) > 1.0))
            max_overrange = float(np.max(np.abs(x_pred)) - 1.0) if overrange_frac > 0 else 0.0
            checks.assert_true(
                "arcsine_swing_available",
                overrange_frac == 0.0,
                "arcsine-linearized drive exceeds the available DAC swing for a "
                "nonzero fraction of samples; residual (uncorrected) MZM "
                "nonlinearity will remain for those samples -- this is the "
                "normal regime at low drive voltage, not a bug",
                severity="warn", value=overrange_frac, threshold=0.0,
            )
            diagnostics["arcsine_overrange_fraction"] = overrange_frac
            diagnostics["arcsine_overrange_max"] = max_overrange
            sig.data = x_pred

        # --- (b) pre-emphasis FFE ---
        oma_penalty_dB = None
        isi_before = isi_after = None
        if tx.ffe_enabled:
            n_fft = 1
            while n_fft < 8 * tx.ffe_taps:
                n_fft *= 2
            n_fft = max(n_fft, 4096)
            freqs, h_cascade = _cascade_freq_response(self.cfg, sig, n_fft)

            # Regularized (Wiener) inverse: W(f) = conj(H)/(|H|^2 + eps).
            # eps is a fixed 1% of the passband max |H|^2 -- a standard Wiener
            # regularization heuristic (Haykin, *Adaptive Filter Theory*), not
            # tuned to any BER/Q target (R1): it exists only to keep the
            # inverse from blowing up where H(f)->0 well outside the signal
            # band, and is derived purely from the cascade response itself.
            eps = 0.01 * np.max(np.abs(h_cascade) ** 2)
            w_target = np.conj(h_cascade) / (np.abs(h_cascade) ** 2 + eps)

            # Frequency-sampling FIR design: IFFT the target response, then
            # window/truncate (centered) to ffe_taps.
            full_ir = np.fft.irfft(w_target, n=n_fft)
            full_ir = np.fft.fftshift(full_ir)
            center = n_fft // 2
            half = tx.ffe_taps // 2
            taps = full_ir[center - half: center - half + tx.ffe_taps]
            win = sps.windows.hann(tx.ffe_taps, sym=True)
            taps = taps * win
            taps = taps / np.sum(taps)  # unity DC gain: preserve average power/level spacing

            papr_before = _papr_dB(sig.data)
            filtered = sps.lfilter(taps, [1.0], sig.data)
            group_delay = (tx.ffe_taps - 1) / 2.0
            papr_after = _papr_dB(filtered)
            oma_penalty_dB = papr_after - papr_before

            # Peak-distortion criterion (Proakis & Salehi §10.3) on the
            # symbol-spaced impulse response of the cascade, before vs after
            # equalization: D = sum_{k!=0} |h_k| / |h_0|.
            isi_before = _peak_distortion(h_cascade, sig.fs, sig.symbol_rate)
            h_eq = h_cascade * np.exp(-1j * 0.0)  # placeholder to keep shapes aligned
            w_full = np.fft.rfft(np.fft.ifftshift(_pad_center(taps, n_fft)), n=n_fft)
            isi_after = _peak_distortion(h_cascade * w_full, sig.fs, sig.symbol_rate)

            checks.assert_true(
                "tx_preemphasis_reduces_isi",
                isi_after <= isi_before * 1.0001,
                "Tx pre-emphasis peak-distortion metric did not improve over the "
                "uncompensated cascade",
                severity="warn", value=isi_after, threshold=isi_before,
            )

            sig.data = filtered
            sig.delay_samples += group_delay
            diagnostics["oma_penalty_dB"] = float(oma_penalty_dB)
            diagnostics["isi_peak_distortion_before"] = float(isi_before)
            diagnostics["isi_peak_distortion_after"] = float(isi_after)

        sig.assert_invariants()
        sig.checks.extend(checks.finalize())
        sig.add_snapshot("TxDSP")
        sig.log.append(LogEntry(
            block="TxDSP",
            params={"arcsine_linearize": tx.arcsine_linearize, "ffe_enabled": tx.ffe_enabled,
                    "ffe_taps": tx.ffe_taps},
            duration_s=time.perf_counter() - t0,
            diagnostics=diagnostics,
        ))
        capture_eye_trace(sig, self.cfg, "02_TxDSP_Tx_electrical")
        return sig


def _papr_dB(x: np.ndarray) -> float:
    p = x.real.astype(float) ** 2
    mean_p = np.mean(p)
    if mean_p <= 0:
        return float("nan")
    return 10.0 * np.log10(np.max(p) / mean_p)


def _pad_center(taps: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    half = len(taps) // 2
    out[:len(taps) - half] = taps[half:]
    out[n - half:] = taps[:half]
    return out


def _peak_distortion(h_freq: np.ndarray, fs: float, symbol_rate: float) -> float:
    """Peak-distortion criterion D = sum_{k!=0}|h_k|/|h_0| on the
    symbol-spaced samples of the time-domain impulse response corresponding
    to `h_freq` (a one-sided rFFT frequency response sampled at `fs`)."""
    n_fft = 2 * (len(h_freq) - 1)
    h_t = np.fft.irfft(h_freq, n=n_fft)
    h_t = np.fft.fftshift(h_t)
    sps_ = int(round(fs / symbol_rate))
    center = n_fft // 2
    symbol_samples = h_t[center % sps_::sps_]
    # keep taps around the center tap
    idx0 = np.argmax(np.abs(symbol_samples))
    h0 = symbol_samples[idx0]
    others = np.delete(symbol_samples, idx0)
    if abs(h0) < 1e-30:
        return float("inf")
    return float(np.sum(np.abs(others)) / abs(h0))
