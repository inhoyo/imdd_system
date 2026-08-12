"""Delay/group-delay bookkeeping (§3.2) must stay self-consistent, and
TimingRecovery's blind estimators must agree with the ground-truth
bookkeeping to within 0.25 UI (§3.2/§10.1)."""
import warnings

import numpy as np

from transmitter.bit_source import BitSource
from transmitter.mapper import Mapper
from transmitter.pulse_shaper import PulseShaper
from transmitter.tx_dsp import TxDSP
from transmitter.dac import DAC
from channel.laser import Laser
from channel.modulator import Modulator
from channel.fiber import Fiber
from channel.photodetector import Photodetector
from receiver.adc import ADC
from receiver.timing_recovery import TimingRecovery


def _run_to_adc(cfg):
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
    return sig


def test_invariants_hold_after_every_stage(small_cfg):
    sig = _run_to_adc(small_cfg)
    sig.assert_invariants()  # would raise DomainError if fs != sps*symbol_rate or len mismatch


def test_ideal_timing_recovery_gives_zero_mismatch(small_cfg):
    small_cfg.receiver.timing_recovery = "ideal"
    sig = _run_to_adc(small_cfg)
    sig = TimingRecovery(small_cfg).recover(sig)
    assert sig.log[-1].diagnostics["mismatch_ui"] == 0.0


def test_gardner_timing_recovery_within_tolerance(small_cfg):
    small_cfg.receiver.timing_recovery = "gardner"
    sig = _run_to_adc(small_cfg)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sig = TimingRecovery(small_cfg).recover(sig)
        alignment_warnings = [wi for wi in w if "timing_estimate_matches_bookkeeping" in str(wi.message)]
    assert sig.log[-1].diagnostics["mismatch_ui"] <= 0.25
    assert not alignment_warnings
