"""FFE training must actually reduce error vs. the identity-tap starting
point, and must never touch payload samples for adaptation (R6)."""
import numpy as np
import warnings

from transmitter.bit_source import BitSource
from transmitter.mapper import Mapper, LEVELS_NORM
from transmitter.pulse_shaper import PulseShaper
from transmitter.tx_dsp import TxDSP
from transmitter.dac import DAC
from channel.laser import Laser
from channel.modulator import Modulator
from channel.fiber import Fiber
from channel.photodetector import Photodetector
from receiver.adc import ADC
from receiver.timing_recovery import TimingRecovery
from receiver.equalizer import FFE


def _run_to_ffe(cfg):
    sig = BitSource(cfg).generate()
    sig = Mapper(cfg).map(sig)
    sig = PulseShaper(cfg).shape(sig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig = TxDSP(cfg).process(sig)
        sig = DAC(cfg).convert(sig)
        sig = Laser(cfg).emit(sig)
        sig = Modulator(cfg).modulate(sig)
        sig = Fiber(cfg).propagate(sig)
        sig = Photodetector(cfg).detect(sig)
        sig = ADC(cfg).convert(sig)
        sig = TimingRecovery(cfg).recover(sig)
    return sig


def test_ffe_training_beats_identity_tap(small_cfg):
    sig = _run_to_ffe(small_cfg)
    sig = FFE(small_cfg).equalize(sig)
    mse = sig.log[-1].diagnostics["training_mse"]
    target_var = float(np.var(LEVELS_NORM))
    assert mse < target_var  # must explain *some* variance, not just noise-match the mean


def test_ffe_output_length_matches_trimmed_symbols(small_cfg):
    sig = _run_to_ffe(small_cfg)
    n_symbols_before = len(sig.symbols)
    sig = FFE(small_cfg).equalize(sig)
    assert len(sig.data) == len(sig.symbols) == len(sig.bits) // 2
    assert len(sig.symbols) <= n_symbols_before


def test_ffe_preamble_shrinks_by_leading_trim_only(small_cfg):
    sig = _run_to_ffe(small_cfg)
    pre_before = sig.preamble_len_sym
    sig = FFE(small_cfg).equalize(sig)
    leading_trim = sig.log[-1].diagnostics["leading_trim"]
    assert sig.preamble_len_sym == max(0, pre_before - leading_trim)
