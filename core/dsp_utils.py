"""Shared DSP primitives: RRC design, resampling, analog filter models,
fractional-delay / jitter application.

Every function here is a building block used by several pipeline stages, so
correctness bugs here are the highest-leverage bugs in the whole simulator —
kept deliberately small, tested in `tests/test_analytic_*`, and documented
with the source formula (R10).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Optional

import numpy as np
from scipy import signal as sps


# ----------------------------------------------------------------------
# Root-raised-cosine pulse
# ----------------------------------------------------------------------
def rrc_taps(beta: float, span_symbols: int, sps_: int) -> np.ndarray:
    """Root-raised-cosine impulse response, unit-energy normalized.

    Closed form (Proakis & Salehi, *Digital Communications*, 5th ed., eq.
    9.2-16; also ITU-T G.9701 Annex A):

        h(t) = (1/sqrt(Ts)) * [sin(pi*t/Ts*(1-b)) + 4*b*t/Ts*cos(pi*t/Ts*(1+b))]
               / [pi*t/Ts * (1 - (4*b*t/Ts)**2)]

    with special-case limits at t=0 and t = +/- Ts/(4b) where the closed form
    is 0/0.
    """
    if beta < 0 or beta > 1:
        raise ValueError(f"rolloff beta must be in [0,1], got {beta}")
    n = span_symbols * sps_
    if n % 2 == 1:
        n += 1  # keep an odd tap count (even n here) for a symmetric center tap
    t_idx = np.arange(-n // 2, n // 2 + 1)
    t = t_idx / sps_  # in units of symbol periods (Ts = 1)
    h = np.zeros_like(t, dtype=float)

    eps = 1e-12
    for i, ti in enumerate(t):
        if abs(ti) < eps:
            h[i] = (1.0 - beta + 4 * beta / np.pi)
        elif beta > 0 and abs(abs(4 * beta * ti) - 1.0) < 1e-6:
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den

    h /= np.sqrt(np.sum(h ** 2))  # unit energy
    return h


def rc_taps(beta: float, span_symbols: int, sps_: int) -> np.ndarray:
    """Raised-cosine (not root-) impulse response, unit-energy normalized.

    Closed form (Proakis & Salehi, eq. 9.2-13):

        h(t) = sinc(t/Ts) * cos(pi*b*t/Ts) / (1 - (2*b*t/Ts)**2)

    with the removable singularity at t = +/- Ts/(2b) handled by its known
    limit, pi/4 * sinc(1/(2b)).
    """
    if beta < 0 or beta > 1:
        raise ValueError(f"rolloff beta must be in [0,1], got {beta}")
    n = span_symbols * sps_
    if n % 2 == 1:
        n += 1
    t_idx = np.arange(-n // 2, n // 2 + 1)
    t = t_idx / sps_
    h = np.zeros_like(t, dtype=float)
    for i, ti in enumerate(t):
        if beta > 0 and abs(abs(2 * beta * ti) - 1.0) < 1e-6:
            h[i] = (np.pi / 4.0) * np.sinc(1.0 / (2 * beta))
        else:
            h[i] = np.sinc(ti) * np.cos(np.pi * beta * ti) / (1 - (2 * beta * ti) ** 2)
    h /= np.sqrt(np.sum(h ** 2))
    return h


def measure_bandwidth_hz(taps: np.ndarray, fs_hz: float, nfft: int = 65536):
    """-3 dB and -20 dB one-sided bandwidth of a real FIR's magnitude response,
    found by linear interpolation of the (linear-magnitude) spectrum onto the
    dB crossing points."""
    n = max(nfft, 8 * len(taps))
    H = np.fft.rfft(taps, n=n)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    mag = np.abs(H)
    mag0 = mag[0] if mag[0] > 0 else np.max(mag)
    mag_dB = 20 * np.log10(np.maximum(mag, 1e-300) / mag0)

    def _crossing(level_dB: float) -> float:
        below = np.where(mag_dB <= level_dB)[0]
        if len(below) == 0:
            return float(freqs[-1])
        i = below[0]
        if i == 0:
            return float(freqs[0])
        f0, f1 = freqs[i - 1], freqs[i]
        d0, d1 = mag_dB[i - 1], mag_dB[i]
        frac = (level_dB - d0) / (d1 - d0) if d1 != d0 else 0.0
        return float(f0 + frac * (f1 - f0))

    return _crossing(-3.0), _crossing(-20.0)


def occupied_bandwidth_hz(rolloff: float, symbol_rate: float) -> float:
    """One-sided occupied bandwidth of an RRC/RC-shaped signal: (1+beta)*Rs/2."""
    return (1.0 + rolloff) * symbol_rate / 2.0


# ----------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------
def resample_rational(x: np.ndarray, fs_in: float, fs_out: float,
                       max_denominator: int = 10_000) -> np.ndarray:
    """Polyphase rational resampling: exact up/down ratio via `Fraction`.

    Uses `scipy.signal.resample_poly` (polyphase FIR, linear-phase Kaiser
    design internally) rather than FFT resampling so it stays well-behaved
    for the very long arrays this simulator produces.
    """
    frac = Fraction(fs_out).limit_denominator(max_denominator) / \
        Fraction(fs_in).limit_denominator(max_denominator)
    frac = frac.limit_denominator(max_denominator)
    up, down = frac.numerator, frac.denominator
    return sps.resample_poly(x, up, down)


def zero_order_hold_upsample(x: np.ndarray, up: int) -> np.ndarray:
    """Sample-and-hold upsample by integer factor `up` (models a DAC ZOH)."""
    if up == 1:
        return x
    return np.repeat(x, up)


def sinc_rolloff_loss_dB(f_hz: float, fs_effective: float) -> float:
    """ZOH sinc(f/fs) magnitude loss at frequency f_hz, relative to DC.

    A DAC's zero-order hold has a frequency response H(f) = sinc(f/fs) (the
    Fourier transform of a rectangular hold pulse of width 1/fs). Reference:
    any DSP text, e.g. Oppenheim & Schafer, *Discrete-Time Signal
    Processing*, sampling-reconstruction chapter.
    """
    x = f_hz / fs_effective
    if x == 0:
        return 0.0
    mag = abs(np.sinc(x))  # numpy sinc is normalized: sinc(x) = sin(pi x)/(pi x)
    return -20.0 * np.log10(mag)


# ----------------------------------------------------------------------
# Analog front-end filter model
# ----------------------------------------------------------------------
def bessel_lowpass_approx(order: int, f_3dB_hz: float, fs_hz: float):
    """Digital Bessel-Thomson lowpass approximating an analog Bessel filter.

    Deviation from a true analog Bessel-Thomson response (R10, named
    `*_approx`): we design directly in the digital domain with
    `scipy.signal.bessel(..., analog=False, norm='mag')`, which internally
    uses a bilinear transform. The bilinear transform warps frequency near
    Nyquist, so the maximally-flat-group-delay property of the analog
    prototype is only preserved for f_3dB well below fs/2 (true here: DAC/PD/
    ADC 3 dB points are all < fs/4 in every provided scenario). We do not
    solve the true continuous-time transmission-line response.
    """
    if f_3dB_hz >= fs_hz / 2:
        raise ValueError(f"f_3dB={f_3dB_hz:.3e} Hz >= Nyquist={fs_hz/2:.3e} Hz")
    sos = sps.bessel(order, f_3dB_hz / (fs_hz / 2), btype="low",
                      analog=False, norm="mag", output="sos")
    return sos


def group_delay_samples(sos, fs_hz: float) -> float:
    """DC group delay of an SOS filter, in samples, via `scipy.signal.group_delay`."""
    b, a = sps.sos2tf(sos)
    w, gd = sps.group_delay((b, a), w=[1e-6], fs=fs_hz)
    return float(gd[0])


def apply_causal_filter(x: np.ndarray, sos) -> np.ndarray:
    """Apply an SOS filter causally (`sosfilt`), matching a real analog stage.

    We deliberately do NOT use `sosfiltfilt` (zero-phase): the physical DAC/
    modulator/PD/ADC front ends are causal, so their group delay is real and
    must be tracked via `Signal.delay_samples` and compensated later (e.g. by
    the Rx equalizer / timing recovery), not erased.
    """
    return sps.sosfilt(sos, x)


# ----------------------------------------------------------------------
# Fractional delay / clock jitter
# ----------------------------------------------------------------------
def fractional_delay_fft(x: np.ndarray, delay_samples: float) -> np.ndarray:
    """Apply a single, common fractional sample delay via an FFT phase ramp.

    x_delayed(t) = IFFT[ X(f) * exp(-j*2*pi*f*delay_samples) ], f in cycles/sample.
    Exact for a single common delay applied to a periodic (FFT-domain)
    signal; used for e.g. deterministic timing-recovery fractional shifts.
    """
    n = len(x)
    xf = np.fft.fft(x)
    freqs = np.fft.fftfreq(n)
    phase = np.exp(-1j * 2 * np.pi * freqs * delay_samples)
    y = np.fft.ifft(xf * phase)
    return y if np.iscomplexobj(x) else np.real(y)


def apply_timing_jitter_approx(x: np.ndarray, fs_hz: float,
                                jitter_seconds: np.ndarray) -> np.ndarray:
    """Per-sample independent clock jitter via a first-order Taylor / Farrow-1
    approximation (R10, named `*_approx`):

        x(t_n + eps_n) ~= x(t_n) + eps_n * dx/dt(t_n)

    Reference: C. Farrow, "A continuously variable digital delay element,"
    ISCAS 1988 — this is the order-1 truncation of the Farrow fractional-
    delay structure. Valid when |eps_n| << 1/fs, which holds throughout this
    simulator (jitter_rms ~ 1e-13-1e-12 s vs sample periods ~1e-11-1e-12 s,
    i.e. eps/T ~ 0.01-0.1). We do not implement the full cubic Farrow
    interpolator.
    """
    dxdt = np.gradient(x) * fs_hz
    return x + jitter_seconds * dxdt


def quadrature_bias_v(channel_cfg) -> float:
    """MZM quadrature bias voltage.

    cos^2(theta_bias) = 0.5  ->  theta_bias = pi/4
    theta = (pi/(2*Vpi)) * V  ->  V_bias = (2*Vpi/pi) * (pi/4) = Vpi/2

    Shared by `transmitter/tx_dsp.py` (predistortion needs to know the bias
    the modulator will apply) and `channel/modulator.py` (the modulator
    itself), so both stay consistent by construction.
    """
    if channel_cfg.modulator_bias == "quadrature":
        return channel_cfg.modulator_Vpi_V / 2.0
    if channel_cfg.modulator_bias == "custom":
        if channel_cfg.modulator_bias_V is None:
            raise ValueError("channel.modulator_bias='custom' requires channel.modulator_bias_V")
        return channel_cfg.modulator_bias_V
    raise ValueError(f"unknown channel.modulator_bias={channel_cfg.modulator_bias!r}")


def symbol_center_indices(n_symbols: int, sps: int, delay_samples: float, array_len: int) -> np.ndarray:
    """Nominal sample indices of each transmitted symbol's center, given the
    cumulative known group delay `delay_samples` bookkept since pulse
    shaping. Used by diagnostic checks (ER, RLM, eye stats) that need to
    relate a post-filtering waveform back to the known transmitted symbol
    sequence; not used anywhere BER is actually counted (that goes through
    proper timing recovery, §10)."""
    idx = np.round(np.arange(n_symbols) * sps + delay_samples).astype(int)
    return idx[(idx >= 0) & (idx < array_len)]


def capture_eye_trace(sig, cfg, label: str, use_intensity: bool = False) -> None:
    """Append one eye-diagram capture (visualization only, R2 -- feeds no
    metric/BER computation) to `sig.metadata['eye_captures']`.

    Called from each DSP block after it finishes, so a run can show the eye
    evolving stage by stage. Windows are 2-UI wide, centered on each
    symbol's nominal center per the CURRENT `sig.delay_samples`/`sig.sps`
    bookkeeping -- the same alignment technique already used (and cross-
    validated against blind Gardner/M&M timing recovery, see
    `tests/test_alignment.py`) throughout this codebase. Capturing at an
    early, not-yet-matched-filtered stage can legitimately show a partially
    open/asymmetric eye -- that is real signal evolution through the chain,
    not a capture bug, and is exactly the point of instrumenting every
    stage.

    `use_intensity=True` extracts |data|^2 (optical power) for complex
    OPTICAL_FIELD data, since "eye diagram" conventionally means an
    intensity trace, not a raw complex field trace.
    """
    if not cfg.plots.enabled:
        return
    sps_ = sig.sps
    if sps_ < 2:
        return  # need >=2 samples/UI for a meaningful eye shape
    start_sym = sig.preamble_len_sym
    n_capture = max(0, min(cfg.plots.max_eye_traces, len(sig.symbols) - start_sym))
    if n_capture == 0:
        return
    x = np.abs(sig.data) ** 2 if use_intensity else np.asarray(sig.data).real
    centers = symbol_center_indices(len(sig.symbols), sps_, sig.delay_samples, len(x))
    centers = centers[start_sym:start_sym + n_capture]
    half = sps_
    traces = [x[c - half:c + half] for c in centers if c - half >= 0 and c + half <= len(x)]
    if not traces:
        return
    sig.metadata.setdefault("eye_captures", []).append({
        "label": label, "traces": np.array(traces), "sps": sps_,
        "units": ("W" if use_intensity else sig.units), "domain": sig.domain.value,
    })


def welch_psd(x: np.ndarray, fs_hz: float, max_points: int = 4096):
    decim = max(1, len(x) // (max_points * 8))
    x_dec = x[::decim]
    fs_dec = fs_hz / decim
    nperseg = min(len(x_dec), max(256, max_points // 2))
    f, pxx = sps.welch(x_dec, fs=fs_dec, nperseg=nperseg)
    return f, pxx
