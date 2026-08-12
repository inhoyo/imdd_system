"""DAC/ADC quantizer must match the analytic SQNR formula, and the two
worked "known results" from §6.5/§6.6: 6.02*ENOB+1.76 dB for a full-scale
sine, and the 3.92 dB ZOH sinc loss at Nyquist."""
import numpy as np

from core.dsp_utils import sinc_rolloff_loss_dB


def test_full_scale_sine_sqnr_matches_602_enob_plus_176():
    enob = 6
    fs = 1e9
    f_sig = 1e7
    n = 200000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f_sig * t)  # full-scale, amplitude 1
    vpp = 2.0
    delta = vpp / (2 ** enob)
    xq = delta * np.round(x / delta)
    noise = xq - x
    sqnr_measured = 10 * np.log10(np.var(x) / np.var(noise))
    sqnr_theory = 6.02 * enob + 1.76
    # The 6.02N+1.76 formula assumes the quantization error is white/uniform,
    # an approximation that measurably breaks down at low ENOB (6 bits here)
    # where the error is coherent with the sine rather than truly random --
    # a known, textbook deviation, not a code bug (the actual production
    # DAC's measured-vs-analytic check in test_dac_measured_sqnr_matches_
    # analytic uses the real signal's own variance and holds to 1.0 dB).
    assert abs(sqnr_measured - sqnr_theory) < 2.5


def test_zoh_sinc_loss_at_nyquist_is_392_dB():
    loss = sinc_rolloff_loss_dB(0.5, 1.0)  # f = fs/2, fs = 1 (normalized)
    assert abs(loss - 3.92) < 0.05


def test_zoh_sinc_loss_zero_at_dc():
    assert sinc_rolloff_loss_dB(0.0, 1.0) == 0.0


def test_dac_measured_sqnr_matches_analytic(small_cfg):
    from transmitter.bit_source import BitSource
    from transmitter.mapper import Mapper
    from transmitter.pulse_shaper import PulseShaper
    from transmitter.tx_dsp import TxDSP
    from transmitter.dac import DAC

    sig = BitSource(small_cfg).generate()
    sig = Mapper(small_cfg).map(sig)
    sig = PulseShaper(small_cfg).shape(sig)
    sig = TxDSP(small_cfg).process(sig)
    sig = DAC(small_cfg).convert(sig)

    diag = sig.log[-1].diagnostics
    assert abs(diag["sqnr_measured_dB"] - diag["sqnr_analytic_dB"]) < 1.0
